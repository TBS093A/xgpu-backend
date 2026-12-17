"""Heartbeat resilience: one broken assignment must not break lease renewals or healthy work."""

from __future__ import annotations

from xgpu.compute.models import Server
from xgpu.db import SessionLocal
from xgpu.jobs.domain import AttemptStatus
from xgpu.jobs.models import Attempt, Task
from xgpu.workloads.python_runtime import AI_PACKAGES


def test_broken_assignment_fails_only_that_attempt_without_breaking_heartbeat(api):
    alice = api.user("alice")
    model = api.blend_model(alice)
    code_ds = api.dataset(alice, {"train.py": b"print('ok')\n"}, name="ddp-code")

    node_a = api.server(alice, capabilities=("pytorch-ddp", "blender-render"), tasks_limit=4, address="10.0.0.1")
    node_b = api.server(alice, capabilities=("pytorch-ddp",), tasks_limit=4, address="10.0.0.2")

    ddp_resp = api.client.post(
        "/jobs",
        json={
            "workload_type": "pytorch-ddp",
            "params": {"code_dataset_id": code_ds["id"], "entrypoint": "train.py", "nodes": 2, "gpus_per_node": 1},
        },
        headers=alice,
    )
    assert ddp_resp.status_code == 201, ddp_resp.text
    ddp_job_id = ddp_resp.json()["id"]

    render_job = api.render_job(alice, model["id"], frame_start=1, frame_end=1, frames_per_task=1)

    api.schedule()

    # Clear the master node's overlay address after placement so pytorch-ddp's build_assignment
    # raises WorkloadError when node_a polls for assignments.
    with SessionLocal() as db:
        master_attempt = (
            db.query(Attempt)
            .join(Task, Task.id == Attempt.task_id)
            .filter(Task.job_id == ddp_job_id, Task.rank == 0)
            .first()
        )
        assert master_attempt is not None
        master_server = db.get(Server, master_attempt.server_id)
        assert master_server is not None
        master_server.address = None
        db.commit()

    # Heartbeat on both nodes must still return 200; node_a gets the healthy blender-render
    # assignment while the broken pytorch-ddp attempt is cleanly marked FAILED.
    hb_a = api.heartbeat(node_a)
    hb_b = api.heartbeat(node_b)

    delivered_job_ids = {a["job_id"] for a in hb_a["assignments"] + hb_b["assignments"]}
    assert render_job["id"] in delivered_job_ids
    assert ddp_job_id not in delivered_job_ids

    with SessionLocal() as db:
        failed_ddp = (
            db.query(Attempt)
            .join(Task, Task.id == Attempt.task_id)
            .filter(Task.job_id == ddp_job_id, Attempt.status == AttemptStatus.FAILED)
            .all()
        )
        assert failed_ddp
        assert any("assignment build failed" in (a.error or "") for a in failed_ddp)


def test_python_runtime_includes_dpo_packages():
    assert any(pkg.startswith("trl==") for pkg in AI_PACKAGES)
    assert any(pkg.startswith("datasets==") for pkg in AI_PACKAGES)
