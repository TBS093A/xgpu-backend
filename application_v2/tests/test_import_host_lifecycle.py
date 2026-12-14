"""INF01 lifecycle of imported hosts: retire on behalf of the plugin, promotion and demotion of the mode."""

from __future__ import annotations

from test_graceful_preemption_and_lifecycle import _attempt_status, _lora_job
from test_plugin_platform_and_mcp import _enable_infra, _host, _project_for

from xgpu.compute.import_api import PROMOTED_REASON
from xgpu.compute.models import Server
from xgpu.db import SessionLocal


def _adopt(server_id: int, uid: str, mode: str = "execution") -> None:
    """Mark a registered node as imported by xgpu-infra (as if the plugin had imported it)."""
    with SessionLocal() as db:
        server = db.get(Server, server_id)
        server.external_plugin_id = "xgpu-infra"
        server.external_uid = uid
        server.management_mode = mode
        db.commit()


def _retire(api, headers, uid: str, **extra):
    return api.client.post(
        "/compute/v1/retire-host",
        json={"external_plugin_id": "xgpu-infra", "external_uid": uid, **extra},
        headers=headers,
    )


def _agent_accepted(api, node: dict) -> bool:
    beat = api.client.post("/agent/v1/heartbeat", json={"running_attempt_ids": []}, headers=node["agent"])
    return beat.status_code == 200


def test_retire_drains_running_work_first_then_parks_the_host_and_revokes_its_agent(api):
    root = api.login("root", "root-password")
    _enable_infra(api, root)
    alice = api.user("alice")
    node = api.server(
        alice, capabilities=("lora-finetune",), gpus=[{"name": "RTX 4090", "memory": 24576, "uuid": "GPU-RET-0"}]
    )
    _adopt(node["id"], "vm-retire")
    _lora_job(api, alice)
    api.schedule()
    (assign,) = api.heartbeat(node)["assignments"]
    aid = assign["attempt_id"]
    api.event(node, aid, status="RUNNING")

    # phase 1: work runs -> drained, not retired yet
    first = _retire(api, alice, "vm-retire", reason="decommission", grace_seconds=60)
    assert first.status_code == 200, first.text
    assert first.json()["retired"] is False and first.json()["remaining_attempts"] == 1
    assert first.json()["server"]["lifecycle_state"] == "DRAINING"
    assert _attempt_status(aid) == "CHECKPOINT_REQUESTED"
    assert _agent_accepted(api, node)  # the agent keeps its token while it checkpoints

    api.client.post(f"/agent/v1/attempts/{aid}/events", json={"status": "CHECKPOINT_SAVED"}, headers=node["agent"])
    api.schedule()

    # phase 2: nothing runs -> parked, offline, agent token revoked; calling again is idempotent
    for _ in range(2):
        done = _retire(api, alice, "vm-retire")
        assert done.status_code == 200, done.text
        body = done.json()
        assert body["retired"] is True and body["remaining_attempts"] == 0
        assert body["server"]["lifecycle_state"] == "MAINTENANCE"
        assert body["server"]["status"] == "OFFLINE"
    assert not _agent_accepted(api, node)


def test_retire_is_bound_to_provenance_and_ownership(api):
    root = api.login("root", "root-password")
    _enable_infra(api, root)
    alice = api.user("alice")
    bob = api.user("bob")
    node = api.server(alice)
    _adopt(node["id"], "vm-alice")

    assert _retire(api, bob, "vm-alice").status_code == 409  # not bob's host
    assert _retire(api, alice, "no-such-host").status_code == 404
    spoofed = api.client.post(
        "/compute/v1/retire-host", json={"external_plugin_id": "xgpu-other", "external_uid": "vm-alice"}, headers=alice
    )
    assert spoofed.status_code == 403


def test_promotion_keeps_the_host_cordoned_and_demotion_revokes_the_agent(api):
    root = api.login("root", "root-password")
    proj = _project_for(api, root, "inf01-mode")
    _enable_infra(api, root)

    created = api.client.post("/compute/v1/import-host", json=_host(proj, uid="vm-mode"), headers=root)
    assert created.status_code == 200, created.text
    server_id = created.json()["server"]["id"]

    promoted = api.client.post(
        "/compute/v1/import-host", json=_host(proj, uid="vm-mode", management_mode="execution"), headers=root
    )
    assert promoted.status_code == 200, promoted.text
    server = promoted.json()["server"]
    assert server["management_mode"] == "execution"
    assert server["lifecycle_state"] == "CORDONED"  # never schedulable before an agent runs
    assert server["lifecycle_reason"] == PROMOTED_REASON
    assert promoted.json()["agent_token"] is None  # no agent token through the plugin channel

    # the operator issues the agent token in Core; demotion revokes it
    token = api.client.post(f"/servers/{server_id}/token", headers=root)
    assert token.status_code == 200, token.text
    agent = {"agent": {"Authorization": f"Bearer {token.json()['token']}"}}
    assert _agent_accepted(api, agent)

    demoted = api.client.post("/compute/v1/import-host", json=_host(proj, uid="vm-mode"), headers=root)
    assert demoted.status_code == 200, demoted.text
    assert demoted.json()["server"]["management_mode"] == "observe-only"
    assert demoted.json()["server"]["lifecycle_state"] == "CORDONED"
    assert not _agent_accepted(api, agent)


def test_demotion_is_refused_while_work_runs_on_the_host(api):
    root = api.login("root", "root-password")
    _enable_infra(api, root)
    alice = api.user("alice")
    node = api.server(
        alice, capabilities=("lora-finetune",), gpus=[{"name": "RTX 4090", "memory": 24576, "uuid": "GPU-DEM-0"}]
    )
    _adopt(node["id"], "vm-busy")
    _lora_job(api, alice)
    api.schedule()
    (assign,) = api.heartbeat(node)["assignments"]
    api.event(node, assign["attempt_id"], status="RUNNING")

    demote = api.client.post("/compute/v1/import-host", json=_host(None, uid="vm-busy"), headers=alice)
    assert demote.status_code == 409 and "drain" in demote.text
    assert _agent_accepted(api, node)
