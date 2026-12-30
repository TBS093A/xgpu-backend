"""Tests for Wave 2 Core Complete: agent self-upgrade, colmap provisioning, webhooks, extended MCP tools, auto-retention."""

from __future__ import annotations

from datetime import timedelta

from xgpu.catalog.storage_stats import invalidate_storage_cache, run_auto_retention_pass
from xgpu.clock import utcnow
from xgpu.compute.live import is_newer_agent_version, is_newer_desktop_version
from xgpu.db import unit_of_work
from xgpu.notifications.service import format_webhook_payload, sign_payload


def test_agent_upgrade_and_colmap_provisioning(client, api, monkeypatch):
    alice = api.user("alice_upg")
    srv = api.server(alice, name="win-gpu-01", capabilities=("inference-server",))

    # Semver and git-SHA comparison
    assert is_newer_agent_version("0.18.0", "v0.19.0") is True
    assert is_newer_agent_version("0.19.0", "v0.19.0") is False
    assert is_newer_agent_version("0.20.0", "v0.19.0") is False
    assert is_newer_agent_version("e0e659e490a9ff45ac6b74a2f64ef0a403f21a54", "v0.19.0", latest_sha="aaaa1111") is True
    assert is_newer_agent_version("e0e659e490a9ff45ac6b74a2f64ef0a403f21a54", "v0.19.0", latest_sha="e0e659e490a9ff45ac6b74a2f64ef0a403f21a54") is False

    # Queue agent_upgrade provision
    upg = client.post(
        f"/servers/{srv['id']}/provisions",
        headers=alice,
        json={"kind": "agent_upgrade", "version": "v0.19.0"},
    )
    assert upg.status_code == 200, upg.text
    assert upg.json()["kind"] == "agent_upgrade"
    assert upg.json()["spec"] == {"version": "v0.19.0"}

    # Queue colmap install_tools provision
    col = client.post(
        f"/servers/{srv['id']}/provisions",
        headers=alice,
        json={"kind": "install_tools", "tools": ["colmap"]},
    )
    assert col.status_code == 200, col.text
    assert col.json()["spec"] == {"tools": ["colmap"]}

    # Queue desktop_upgrade provision and verify desktop_version tracking + update availability
    assert is_newer_desktop_version(None, "v0.9.0") is False
    assert is_newer_desktop_version("0.8.0", "v0.9.0") is True
    assert is_newer_desktop_version("0.9.0", "v0.9.0") is False

    reg = client.put(
        "/agent/v1/self",
        headers=srv["agent"],
        json={
            "capabilities": ["inference-server"],
            "agent_version": "v0.20.0",
            "desktop_version": "0.8.0",
            "runner": "native",
        },
    )
    assert reg.status_code == 200, reg.text

    monkeypatch.setattr("xgpu.compute.live.get_latest_agent_release", lambda: ("v0.20.0", None))
    monkeypatch.setattr("xgpu.compute.live.get_latest_desktop_version", lambda: "v0.9.0")
    details = client.get(f"/servers/{srv['id']}", headers=alice)
    assert details.status_code == 200, details.text
    body = details.json()
    assert body["agent_version"] == "v0.20.0"
    assert body["update_available"] is False
    assert body["desktop_version"] == "0.8.0"
    assert body["latest_desktop_version"] == "v0.9.0"
    assert body["desktop_update_available"] is True

    desk_upg = client.post(
        f"/servers/{srv['id']}/provisions",
        headers=alice,
        json={"kind": "desktop_upgrade", "version": "v0.9.0"},
    )
    assert desk_upg.status_code == 200, desk_upg.text
    assert desk_upg.json()["kind"] == "desktop_upgrade"
    assert desk_upg.json()["spec"] == {"version": "v0.9.0"}

    # Heartbeat delivers desktop_upgrade directive to agent
    hb = client.post(
        "/agent/v1/heartbeat",
        headers=srv["agent"],
        json={"running_attempt_ids": []},
    )
    assert hb.status_code == 200, hb.text
    kinds = [p["kind"] for p in hb.json().get("provisions", [])]
    assert "desktop_upgrade" in kinds

    # Controlled agent shutdown -> re-registration automatically returns node to SCHEDULABLE
    sd = client.post(
        "/agent/v1/shutdown",
        headers=srv["agent"],
        json={"grace_seconds": 30, "reason": "controlled agent shutdown"},
    )
    assert sd.status_code == 200, sd.text
    assert sd.json()["lifecycle_state"] == "MAINTENANCE"
    re_reg = client.put(
        "/agent/v1/self",
        headers=srv["agent"],
        json={"capabilities": ["inference-server"], "agent_version": "v0.20.0", "runner": "native"},
    )
    assert re_reg.status_code == 200, re_reg.text
    after = client.get(f"/servers/{srv['id']}", headers=alice)
    assert after.status_code == 200 and after.json()["lifecycle_state"] == "SCHEDULABLE"

    # Scoped PAT with servers:manage can cordon & uncordon a node
    pat = client.post(
        "/tokens/pat",
        headers=alice,
        json={"name": "ops-lifecycle", "scopes": ["servers:read", "servers:manage"]},
    )
    assert pat.status_code in (200, 201), pat.text
    pat_hdr = {"Authorization": f"Bearer {pat.json()['token']}"}
    assert client.post(f"/servers/{srv['id']}/cordon", headers=pat_hdr, json={"reason": "test"}).status_code == 200
    assert client.post(f"/servers/{srv['id']}/uncordon", headers=pat_hdr, json={}).status_code == 200


def test_webhooks_crud_ssrf_guard_and_formatting(client, api, monkeypatch):
    alice = api.user("alice_wh")

    ev_cat = client.get("/webhooks/events", headers=alice)
    assert ev_cat.status_code == 200
    assert any(item["event"] == "storage.alert" for item in ev_cat.json())

    # SSRF metadata host rejected
    bad = client.post(
        "/webhooks",
        headers=alice,
        json={"name": "ssrf", "url": "http://169.254.169.254/latest", "kind": "generic", "events": ["job.failed"]},
    )
    assert bad.status_code == 422

    # Create Discord webhook
    created = client.post(
        "/webhooks",
        headers=alice,
        json={
            "name": "Discord Alerts",
            "url": "https://discord.com/api/webhooks/123/abc",
            "kind": "discord",
            "events": ["job.failed", "storage.alert"],
        },
    )
    assert created.status_code == 201, created.text
    wh_id = created.json()["id"]

    # Patch active flag & test delivery (mocked HTTP)
    patch = client.patch(f"/webhooks/{wh_id}", headers=alice, json={"is_active": False})
    assert patch.status_code == 200 and patch.json()["is_active"] is False

    monkeypatch.setattr("xgpu.notifications.service.deliver_webhook_once", lambda *a, **kw: (204, None))
    ping = client.post(f"/webhooks/{wh_id}/test", headers=alice)
    assert ping.status_code == 200
    assert ping.json() == {"ok": True, "status_code": 204, "error": None}

    # Payload formatting & HMAC signature
    discord_body = format_webhook_payload("discord", "job.failed", {"title": "Failed", "message": "OOM"})
    assert "embeds" in discord_body
    slack_body = format_webhook_payload("slack", "storage.alert", {"title": "Disk 86%", "message": "Clean up"})
    assert "blocks" in slack_body
    assert sign_payload("secret", b"{}").startswith("sha256=")

    assert client.delete(f"/webhooks/{wh_id}", headers=alice).status_code == 204


def test_extended_core_mcp_tools_and_auto_retention(client, api, storage):
    alice = api.user("alice_mcp")
    tools_resp = client.get("/mcp/tools", headers=alice)
    assert tools_resp.status_code == 200, tools_resp.text
    names = {t["name"] for t in tools_resp.json()["tools"]}
    for expected in (
        "jobs.list_jobs",
        "jobs.submit_job",
        "pipelines.list_pipelines",
        "storage.get_stats",
        "storage.preview_cleanup",
        "compute.list_pools",
        "endpoints.create_key",
    ):
        assert expected in names, f"Missing MCP tool {expected}"

    # Call all read-only Wave 2 Core MCP tools via JSON-RPC
    for tool_name in (
        "storage.get_stats",
        "storage.preview_cleanup",
        "jobs.list_jobs",
        "pipelines.list_pipelines",
        "compute.list_pools",
        "experiments.list_experiments",
    ):
        rpc = client.post(
            "/mcp",
            headers=alice,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool_name, "arguments": {}}},
        )
        assert rpc.status_code == 200, rpc.text
        body = rpc.json()
        assert "result" in body and not body["result"].get("isError"), body

    # Auto-retention pass cleans stale keys when disk >= trigger threshold
    storage._capacity_bytes = 1000
    old_ts = utcnow() - timedelta(hours=72)
    storage.put("1/logs/00000000-0000-0000-0000-000000000001/1.log", b"x" * 850, modified_at=old_ts)
    invalidate_storage_cache(storage)

    with unit_of_work() as db:
        res = run_auto_retention_pass(db, storage)
    assert res["ran"] is True
    assert res["deleted_count"] == 1
    assert "1/logs/00000000-0000-0000-0000-000000000001/1.log" not in storage.objects
