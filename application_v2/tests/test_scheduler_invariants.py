"""Stateful scheduler invariants & real PostgreSQL head-of-line fairness tests (P1)."""

from __future__ import annotations

import math
import time
from datetime import timedelta

from xgpu.clock import utcnow
from xgpu.db import SessionLocal
from xgpu.jobs.models import Attempt, AttemptStatus


def _assert_at_most_one_active_lease_per_gpu() -> None:
    """Invariant: across ALL active attempts in PostgreSQL, no GPU UUID may be leased more than once."""
    with SessionLocal() as session:
        active = (
            session.query(Attempt)
            .filter(Attempt.status.in_((AttemptStatus.ASSIGNED, AttemptStatus.RUNNING)))
            .all()
        )
        seen_gpus: dict[str, str] = {}
        for att in active:
            for gpu_uuid in att.allocated_gpu_uuids or []:
                assert gpu_uuid not in seen_gpus, (
                    f"GPU {gpu_uuid} double-leased by attempts {seen_gpus[gpu_uuid]} and {att.id}"
                )
                seen_gpus[gpu_uuid] = att.id


def test_scheduler_lease_state_machine_invariants_across_expire_retry_and_late_events(api) -> None:
    """Replay allocate -> heartbeat -> expire -> retry -> late_complete -> complete checking invariants after every step."""
    alice = api.user("inv_alice")
    srv = api.server(
        alice,
        name="inv-gpu-host",
        tasks_limit=2,
        gpus=[{"index": 0, "uuid": "GPU-INV-0", "name": "NVIDIA RTX 4090", "memory": 24000}],
    )
    scene = api.blend_model(alice, name="inv-scene")
    j1 = api.render_job(alice, scene["id"], frame_start=1, frame_end=1)
    j2 = api.render_job(alice, scene["id"], frame_start=1, frame_end=1)

    t = utcnow()
    # Step 1: allocate j1 onto the single GPU; j2 must wait because GPU-INV-0 is busy
    api.schedule(now=t)
    _assert_at_most_one_active_lease_per_gpu()
    (a1,) = api.heartbeat(srv)["assignments"]
    api.event(srv, a1["attempt_id"], status="RUNNING")
    _assert_at_most_one_active_lease_per_gpu()

    # Step 2: expire a1 lease -> LOST & requeued; next schedule must assign cleanly without double-lease
    api.schedule(now=t + timedelta(seconds=120))
    _assert_at_most_one_active_lease_per_gpu()

    api.heartbeat(srv)
    api.schedule(now=utcnow())
    _assert_at_most_one_active_lease_per_gpu()
    (a2,) = api.heartbeat(srv)["assignments"]
    assert a2["attempt_id"] != a1["attempt_id"]
    api.event(srv, a2["attempt_id"], status="RUNNING")
    api.storage.put(a2["outputs"]["prefix"] + "frame_0001.png", b"GOOD_A2")
    _assert_at_most_one_active_lease_per_gpu()

    # Step 3: late SUCCEEDED from expired a1 is ignored; a2 completes cleanly; then j2 gets GPU-INV-0
    api.event(srv, a1["attempt_id"], status="SUCCEEDED")
    api.event(srv, a2["attempt_id"], status="SUCCEEDED")
    _assert_at_most_one_active_lease_per_gpu()

    api.heartbeat(srv)
    api.schedule(now=utcnow())
    _assert_at_most_one_active_lease_per_gpu()
    (a3,) = api.heartbeat(srv)["assignments"]
    assert a3["attempt_id"] not in (a1["attempt_id"], a2["attempt_id"])
    api.event(srv, a3["attempt_id"], status="RUNNING")
    api.storage.put(a3["outputs"]["prefix"] + "frame_0001.png", b"GOOD_J2")
    api.event(srv, a3["attempt_id"], status="SUCCEEDED")
    _assert_at_most_one_active_lease_per_gpu()

    assert api.job(alice, j1["id"])["status"] == "SUCCEEDED"
    assert api.job(alice, j2["id"])["status"] == "SUCCEEDED"


def test_real_postgresql_reconciler_head_of_line_fairness_and_p95_latency(api) -> None:
    """Real PostgreSQL reconcile() schedules an eligible tail job behind unschedulable head-of-line jobs with low p95."""
    alice = api.user("fair_alice")
    # Worker ONLY supports blender-render (cannot run lora-finetune jobs sitting at the head of the queue)
    srv = api.server(
        alice,
        name="fair-render-worker",
        tasks_limit=2,
        capabilities=("blender-render",),
        gpus=[{"index": 0, "uuid": "GPU-FAIR-0", "name": "NVIDIA RTX 4090", "memory": 24000}],
    )
    base_model = api.ai_model(alice, ("config.json",), name="fair-llm")
    ds = api.dataset(alice, {"train.jsonl": b"{}\n"}, name="fair-ds")

    # Enqueue 15 unschedulable LoRA jobs at the head of the real PostgreSQL queue
    for i in range(15):
        resp = api.client.post(
            "/jobs",
            headers=alice,
            json={
                "workload_type": "lora-finetune",
                "params": {
                    "ai_model_id": base_model["id"],
                    "dataset_id": ds["id"],
                    "device": "CUDA",
                    "name": f"blocked-head-{i}",
                },
            },
        )
        assert resp.status_code == 201, resp.text

    # Enqueue 1 eligible blender-render job at the tail of the queue
    scene = api.blend_model(alice, name="eligible-tail-scene")
    tail_job = api.render_job(alice, scene["id"], frame_start=1, frame_end=1)

    latencies_ms: list[float] = []
    t = utcnow()
    assigned_tail = False
    for step in range(5):
        start = time.perf_counter()
        api.schedule(now=t + timedelta(seconds=step))
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        assignments = api.heartbeat(srv)["assignments"]
        if assignments:
            assert assignments[0]["job_id"] == tail_job["id"]
            assigned_tail = True
            break

    assert assigned_tail, "Head-of-line blocked jobs starved eligible tail job in real PostgreSQL reconciler"
    _assert_at_most_one_active_lease_per_gpu()
    ordered = sorted(latencies_ms)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    assert p95 < 1000.0, f"Real reconcile() p95 too high: {p95:.1f}ms"
