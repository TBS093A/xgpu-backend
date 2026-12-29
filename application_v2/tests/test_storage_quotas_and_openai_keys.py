"""Tests for Storage Quota, >85% Disk Alerts, Stale Artifact Cleanup, OpenAI /v1/models & Endpoint API Keys."""

from __future__ import annotations

from datetime import timedelta

from xgpu.catalog.storage_stats import invalidate_storage_cache
from xgpu.clock import utcnow


def test_storage_alert_threshold_and_project_quota_enforcement(client, api, storage):
    alice = api.user("alice_quota")

    # Simulate an 88% full storage drive (>85% critical threshold)
    storage._capacity_bytes = 1000
    storage.put("999/unused/big.bin", b"x" * 880)
    invalidate_storage_cache(storage)

    stats = client.get("/storage/stats", headers=alice)
    assert stats.status_code == 200, stats.text
    body = stats.json()
    assert body["capacity"]["used_percent"] == 88.0
    assert body["alert"]["level"] == "critical"
    assert any("85%" in reason for reason in body["alert"]["reasons"])

    # Create organization + project with tight soft/hard storage quotas
    org = client.post("/organizations", headers=alice, json={"slug": "quota-org", "name": "Quota Org"}).json()
    proj = client.post(
        f"/organizations/{org['id']}/projects",
        headers=alice,
        json={
            "slug": "quota-proj",
            "name": "Quota Proj",
            "storage_soft_quota_bytes": 500,
            "storage_hard_quota_bytes": 1000,
        },
    )
    assert proj.status_code == 201, proj.text
    proj_id = proj.json()["id"]

    # Validate invalid quota pair rejected (soft > hard)
    bad = client.patch(
        f"/projects/{proj_id}/quota",
        headers=alice,
        json={"storage_soft_quota_bytes": 2000, "storage_hard_quota_bytes": 1000},
    )
    assert bad.status_code == 422

    # Tighten project quota to 200 bytes and add a 250-byte catalog dataset file
    upd = client.patch(
        f"/projects/{proj_id}/quota",
        headers=alice,
        json={"storage_soft_quota_bytes": 100, "storage_hard_quota_bytes": 200},
    )
    assert upd.status_code == 200, upd.text
    assert upd.json()["storage_hard_quota_bytes"] == 200

    ds = client.post("/datasets", headers=alice, json={"name": "ds-1", "project_id": proj_id})
    assert ds.status_code == 200, ds.text
    ds_prefix = ds.json()["path"]
    storage.put(f"{ds_prefix}data.bin", b"a" * 250)
    invalidate_storage_cache(storage)

    pstats = client.get(f"/storage/stats?project_id={proj_id}", headers=alice).json()
    assert pstats["quota"]["scope"] == "project"
    assert pstats["quota"]["hard_exceeded"] is True
    assert pstats["alert"]["level"] == "critical"

    # Next catalog creation in the over-quota project is blocked with HTTP 507
    blocked = client.post("/ai/models", headers=alice, json={"name": "blocked-llm", "project_id": proj_id})
    assert blocked.status_code == 507


def test_storage_cleanup_preview_and_safe_deletion(client, api, storage):
    alice = api.user("alice_clean")
    bob = api.user("bob_clean")
    old_ts = utcnow() - timedelta(hours=72)
    fresh_ts = utcnow() - timedelta(minutes=10)

    # Create a live AI model for Alice (must NEVER be deleted!) and one for Bob
    m = client.post("/ai/models", headers=alice, json={"name": "Qwen2.5-0.5B"}).json()
    bob_m = client.post("/ai/models", headers=bob, json={"name": "Bob-Model"}).json()
    alice_id = m["user_id"]
    bob_id = bob_m["user_id"]
    live_key = f"{m['path']}weights.bin"
    storage.put(live_key, b"L" * 300, modified_at=old_ts)

    # Plant stale orphaned keys for Alice & Bob + one fresh orphan under grace window
    alice_orphan = f"{alice_id}/ai_models/99999/stale.bin"
    alice_log = f"{alice_id}/logs/00000000-0000-0000-0000-000000000001/1.log"
    alice_fresh = f"{alice_id}/ai_models/88888/fresh.bin"
    bob_orphan = f"{bob_id}/ai_models/77777/bobs_stale.bin"
    storage.put(alice_orphan, b"O" * 500, modified_at=old_ts)
    storage.put(alice_log, b"G" * 120, modified_at=old_ts)
    storage.put(alice_fresh, b"F" * 400, modified_at=fresh_ts)
    storage.put(bob_orphan, b"B" * 600, modified_at=old_ts)
    invalidate_storage_cache(storage)

    # Preview for Alice only sees Alice's stale keys (NOT live_key, NOT fresh_ts, NOT bob_orphan)
    prev = client.get("/storage/cleanup/preview?min_age_hours=24", headers=alice)
    assert prev.status_code == 200, prev.text
    pdata = prev.json()
    assert pdata["total_count"] == 2
    assert pdata["total_bytes"] == 620
    sample_keys = {s["key"] for s in pdata["samples"]}
    assert sample_keys == {alice_orphan, alice_log}

    # Dry-run does not delete anything
    dry = client.post("/storage/cleanup", headers=alice, json={"min_age_hours": 24, "dry_run": True})
    assert dry.status_code == 200, dry.text
    assert dry.json()["deleted_count"] == 0
    assert alice_orphan in storage.objects

    # Live cleanup deletes ONLY Alice's stale keys
    res = client.post("/storage/cleanup", headers=alice, json={"min_age_hours": 24, "dry_run": False})
    assert res.status_code == 200, res.text
    assert res.json()["deleted_count"] == 2
    assert res.json()["reclaimed_bytes"] == 620
    assert live_key in storage.objects
    assert alice_fresh in storage.objects
    assert bob_orphan in storage.objects
    assert alice_orphan not in storage.objects
    assert alice_log not in storage.objects


def test_endpoint_scoped_api_keys_and_openai_models_api(client, api, storage):
    alice = api.user("alice_epk")
    m1 = api.ai_model(alice, {"model.gguf": b"gguf"}, name="Qwen2.5-0.5B-Instruct")

    ep1 = client.post(
        "/endpoints",
        headers=alice,
        json={"name": "qwen-chat-1", "params": {"ai_model_id": m1["id"], "task": "text-generation", "runtime": "llama-cpp"}},
    ).json()
    client.post(
        "/endpoints",
        headers=alice,
        json={"name": "qwen-chat-2", "params": {"ai_model_id": m1["id"], "task": "text-generation", "runtime": "llama-cpp"}},
    )

    # Issue a scoped API key strictly bound to ep1
    created = client.post(f"/endpoints/{ep1['id']}/keys", headers=alice, json={"name": "cursor-ide", "rpm_limit": 120})
    assert created.status_code == 201, created.text
    key_row = created.json()
    raw_key = key_row["api_key"]
    assert raw_key.startswith("xgpu_ep_")

    # List keys (must NOT expose raw secret)
    listed = client.get(f"/endpoints/{ep1['id']}/keys", headers=alice)
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert "api_key" not in listed.json()[0]

    # OpenAI /v1/models with scoped key lists ONLY ep1 (NOT ep2)
    ep_headers = {"Authorization": f"Bearer {raw_key}"}
    models_resp = client.get("/v1/models", headers=ep_headers)
    assert models_resp.status_code == 200, models_resp.text
    model_ids = [item["id"] for item in models_resp.json()["data"]]
    assert model_ids == ["qwen-chat-1"]

    # /v1/models/qwen-chat-1 works, /v1/models/qwen-chat-2 is forbidden (403)
    assert client.get("/v1/models/qwen-chat-1", headers=ep_headers).status_code == 200
    assert client.get("/v1/models/qwen-chat-2", headers=ep_headers).status_code == 403

    # Scoped endpoint key CANNOT access datasets or manage endpoints
    assert client.get("/datasets", headers=ep_headers).status_code == 403
    assert client.delete(f"/endpoints/{ep1['id']}", headers=ep_headers).status_code == 403

    # Non-blocking /v1/completions on ep1 queues request (202 when wait_seconds=0)
    comp = client.post(
        "/v1/completions",
        headers=ep_headers,
        json={"model": "qwen-chat-1", "prompt": "Hello", "wait_seconds": 0},
    )
    assert comp.status_code == 202, comp.text
    req_id = comp.json()["id"]
    poll = client.get(f"/endpoints/{ep1['id']}/requests/{req_id}", headers=ep_headers)
    assert poll.status_code == 200, poll.text
    assert poll.json()["status"] == "PENDING"

    # Rotate key: old secret stops working immediately, new secret works
    rot = client.post(f"/endpoints/{ep1['id']}/keys/{key_row['id']}/rotate", headers=alice)
    assert rot.status_code == 200, rot.text
    new_secret = rot.json()["api_key"]
    assert new_secret != raw_key
    assert client.get("/v1/models", headers=ep_headers).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {new_secret}"}).status_code == 200

    # Revoke rotated key -> 401
    rev = client.delete(f"/endpoints/{ep1['id']}/keys/{rot.json()['id']}", headers=alice)
    assert rev.status_code == 204
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {new_secret}"}).status_code == 401
