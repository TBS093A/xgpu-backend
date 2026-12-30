"""Real PostgreSQL scheduler fairness & p95 latency tests using the actual reconcile() loop.

Unlike an in-memory simulation, this exercises the real SQLAlchemy/PostgreSQL reconciler,
SKIP LOCKED placement queries, and resource vector matching against blocked head-of-line jobs.
"""

from __future__ import annotations

import math
import time
from datetime import timedelta

from xgpu.clock import utcnow
from xgpu.compute.models import Server, ServerStatus
from xgpu.db import SessionLocal
from xgpu.identity.models import User, UserRole
from xgpu.jobs.domain import JobStatus, TaskStatus
from xgpu.jobs.models import Job, Task, TaskGroup
from xgpu.scheduling.reconciler import reconcile


def test_real_postgres_reconciler_fairness_behind_blocked_head_and_p95_latency(api) -> None:
    """Jobs queued behind unschedulable head-of-line jobs must be placed on real Postgres without starvation."""
    now = utcnow()
    with SessionLocal() as db:
        owner = User(
            login="scale_owner",
            email="scale_owner@example.com",
            password="x",
            role=UserRole.ADMIN,
            is_active=True,
        )
        db.add(owner)
        db.flush()

        # 20 online GPU nodes with 24 GB VRAM each (cannot fit 80 GB blocked jobs, CAN fit 8 GB jobs)
        for i in range(20):
            db.add(
                Server(
                    name=f"pg-scale-node-{i:03d}",
                    user_id=owner.id,
                    token_hash=f"scale-tok-{i:03d}",
                    status=ServerStatus.ONLINE,
                    last_heartbeat_at=now,
                    capabilities=["batch-inference"],
                    tasks_limit=4,
                    gpu=[
                        {
                            "uuid": f"GPU-SCALE-{i:03d}",
                            "name": "RTX 4090",
                            "memory": 24576,
                        }
                    ],
                    cpu={"cores": 16},
                    ram="65536",
                )
            )
        db.flush()

        # 40 older head-of-line jobs requiring 80 GB VRAM (unschedulable on 24 GB nodes)
        blocked_ids: list[str] = []
        for i in range(40):
            created = now - timedelta(seconds=200 - i)
            job = Job(
                user_id=owner.id,
                workload_type="batch-inference",
                params={"ai_model_id": 1, "dataset_id": 1, "task": "embeddings", "device": "CUDA", "min_gpu_memory_mb": 80000},
                status=JobStatus.PENDING,
                priority=10,
                created_at=created,
            )
            db.add(job)
            db.flush()
            grp = TaskGroup(job_id=job.id, index=0, size=1)
            db.add(grp)
            db.flush()
            db.add(
                Task(
                    job_id=job.id,
                    group_id=grp.id,
                    index=0,
                    spec={"device": "CUDA", "min_gpu_memory_mb": 80000, "gpus": 1},
                    status=TaskStatus.PENDING,
                )
            )
            blocked_ids.append(job.id)

        # 20 newer runnable jobs behind them requiring 8 GB VRAM (schedulable immediately!)
        runnable_ids: list[str] = []
        for i in range(20):
            created = now - timedelta(seconds=50 - i)
            job = Job(
                user_id=owner.id,
                workload_type="batch-inference",
                params={"ai_model_id": 1, "dataset_id": 1, "task": "embeddings", "device": "CUDA", "min_gpu_memory_mb": 8000},
                status=JobStatus.PENDING,
                priority=0,
                created_at=created,
            )
            db.add(job)
            db.flush()
            grp = TaskGroup(job_id=job.id, index=0, size=1)
            db.add(grp)
            db.flush()
            db.add(
                Task(
                    job_id=job.id,
                    group_id=grp.id,
                    index=0,
                    spec={"device": "CUDA", "min_gpu_memory_mb": 8000, "gpus": 1},
                    status=TaskStatus.PENDING,
                )
            )
            runnable_ids.append(job.id)
        db.commit()

    latencies_ms: list[float] = []
    first_tail_pass: int | None = None
    for tick in range(1, 6):
        with SessionLocal() as db:
            t0 = time.perf_counter()
            reconcile(db, now + timedelta(seconds=tick))
            db.commit()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            placed_runnable = (
                db.query(Task)
                .filter(Task.job_id.in_(runnable_ids), Task.status == TaskStatus.ASSIGNED)
                .count()
            )
            if placed_runnable > 0 and first_tail_pass is None:
                first_tail_pass = tick
            if placed_runnable == len(runnable_ids):
                break

    with SessionLocal() as db:
        placed_runnable = (
            db.query(Task)
            .filter(Task.job_id.in_(runnable_ids), Task.status == TaskStatus.ASSIGNED)
            .count()
        )
        placed_blocked = (
            db.query(Task)
            .filter(Task.job_id.in_(blocked_ids), Task.status == TaskStatus.ASSIGNED)
            .count()
        )

    ordered = sorted(latencies_ms)
    p95_ms = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    assert placed_blocked == 0, "80 GB jobs must not be placed on 24 GB nodes"
    assert placed_runnable == len(runnable_ids), f"expected all {len(runnable_ids)} runnable jobs placed, got {placed_runnable}"
    assert first_tail_pass == 1, f"tail jobs behind blocked head should schedule on pass 1, took {first_tail_pass}"
    assert p95_ms < 2000.0, f"real PostgreSQL reconcile() p95 latency too high: {p95_ms:.1f}ms"
