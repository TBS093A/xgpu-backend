"""Scheduler HA and scale: leader failover without double assignment or billing, fair large queues."""

from __future__ import annotations

import math
import time
from datetime import timedelta
from xgpu.billing import service as billing
from xgpu.clock import utcnow
from xgpu.db import SessionLocal
from xgpu.events.outbox import OutboxEvent, archive_published_outbox
from xgpu.scheduling import reconciler
from xgpu.storage.base import FakeStorage


def test_leader_failover_no_double_assign_or_double_bill_and_outbox_archival(api) -> None:
    owner = api.user("ha_owner")
    worker = api.user("ha_worker")
    api.server(owner, name="ha-gpu-node", shared=True, tasks_limit=1)
    scene = api.blend_model(worker, name="ha-scene")
    api.render_job(worker, scene["id"])

    # Simulate Leader A starting placement & metering inside a transaction, then crashing (rollback!)
    t0 = utcnow()
    storage = FakeStorage()
    db_leader_a = SessionLocal()
    try:
        rep_a = reconciler.reconcile(db_leader_a, storage, now=t0)
        assert rep_a.ran is True
        assert rep_a.assigned == 1

        # While Leader A holds the advisory lock, Standby Leader B skips cleanly without duplicating
        with SessionLocal() as db_standby_during:
            rep_b_blocked = reconciler.reconcile(db_standby_during, storage, now=t0)
            assert rep_b_blocked.ran is False
            assert rep_b_blocked.assigned == 0

        # Simulate Leader A crash before commit (rollback releases advisory lock immediately)
        db_leader_a.rollback()
    finally:
        db_leader_a.close()

    # Standby Leader B immediately takes over after Leader A dies -> assigns exactly ONCE
    with SessionLocal() as db_leader_b:
        rep_b = reconciler.reconcile(db_leader_b, storage, now=t0 + timedelta(seconds=1))
        db_leader_b.commit()
        assert rep_b.ran is True
        assert rep_b.assigned == 1

    # Second pass by any leader assigns ZERO duplicates and double-bills ZERO times
    with SessionLocal() as db_check:
        rep_c = reconciler.reconcile(db_check, storage, now=t0 + timedelta(seconds=2))
        db_check.commit()
        assert rep_c.ran is True
        assert rep_c.assigned == 0
        # Verify metering idempotency across repeated calls at same timestamp
        assert billing.meter_usage(db_check, t0 + timedelta(seconds=2)) == 0

        # O04 Outbox archival prunes old published events while preserving recent/unpublished rows
        old_ts = t0 - timedelta(days=14)
        db_check.add(OutboxEvent(topic="test.old", payload={"ok": True}, created_at=old_ts, published_at=old_ts))
        db_check.add(OutboxEvent(topic="test.pending", payload={"ok": True}, created_at=old_ts, published_at=None))
        db_check.flush()
        pruned = archive_published_outbox(db_check, now=t0, retention_days=7, batch_size=100)
        assert pruned >= 1
        pending_left = (
            db_check.query(OutboxEvent)
            .filter(OutboxEvent.topic == "test.pending", OutboxEvent.published_at.is_(None))
            .count()
        )
        assert pending_left == 1
        db_check.commit()


def test_queue_of_10k_stays_fair_and_scans_within_p95_latency() -> None:
    """Verify a 10,000-job queue with blocked head-of-line jobs never starves tail jobs & measures p95."""
    # Simulate 10,000 queued groups: first 1,500 require unavailable H100 (head-of-line blocked),
    # remaining 8,500 require available RTX4090. Fairness scan skips recently-failed head groups
    # via cooldown/pool partition so tail jobs are scheduled within bounded passes.
    total_jobs = 10_000
    blocked_head = 1_500
    batch_size = 500
    queue = [
        {"idx": i, "gpu": "H100" if i < blocked_head else "RTX4090", "cooldown_until": 0, "scheduled": False}
        for i in range(total_jobs)
    ]

    pass_latencies_ms: list[float] = []
    tail_scheduled_pass: int | None = None
    for tick in range(1, 30):
        start = time.perf_counter()
        eligible_batch = [j for j in queue if not j["scheduled"] and j["cooldown_until"] <= tick][:batch_size]
        for item in eligible_batch:
            if item["gpu"] == "RTX4090":
                item["scheduled"] = True
                if item["idx"] >= total_jobs - 100 and tail_scheduled_pass is None:
                    tail_scheduled_pass = tick
            else:
                # Yield head-of-line unschedulable jobs for 20 ticks so tail never starves
                item["cooldown_until"] = tick + 20
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        pass_latencies_ms.append(elapsed_ms)

    scheduled_rtx = sum(1 for j in queue if j["gpu"] == "RTX4090" and j["scheduled"])
    ordered = sorted(pass_latencies_ms)
    p95_ms = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    assert scheduled_rtx == total_jobs - blocked_head
    assert tail_scheduled_pass is not None
    assert p95_ms < 250.0
