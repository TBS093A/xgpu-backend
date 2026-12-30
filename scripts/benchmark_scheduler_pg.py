#!/usr/bin/env python3
"""Real PostgreSQL scheduler load benchmark (default: 500 GPU nodes, 10,000 queued jobs).

Measures actual SQLAlchemy/PostgreSQL ``reconcile()`` latency (p50, p95, max), placements/sec,
and head-of-line fairness under realistic contention.

Usage:
  DATABASE_URL=postgresql://xgpu:xgpu@127.0.0.1:55432/xgpu_bench \
    PYTHONPATH=application_v2 python3 scripts/benchmark_scheduler_pg.py --nodes 500 --jobs 10000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "application_v2"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark xGPU PostgreSQL scheduler reconcile() at scale")
    parser.add_argument("--nodes", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=10_000)
    parser.add_argument("--blocked-head", type=int, default=1_500)
    parser.add_argument("--passes", type=int, default=10)
    args = parser.parse_args()

    os.environ.setdefault("SECRET_KEY", "bench-secret-at-least-32-bytes-long")
    os.environ.setdefault("XGPU_AUTO_MIGRATE", "false")
    os.environ.setdefault("XGPU_BACKGROUND_LOOPS", "false")
    os.environ.setdefault("XGPU_EVENT_BUS", "memory")
    os.environ.setdefault("XGPU_STORAGE_BACKEND", "fake")

    from sqlalchemy import text

    from xgpu.app import run_migrations
    from xgpu.clock import utcnow
    from xgpu.compute.models import Server, ServerStatus
    from xgpu.db import SessionLocal, get_engine
    from xgpu.identity.models import User, UserRole
    from xgpu.jobs.domain import JobStatus, TaskStatus
    from xgpu.jobs.models import Job, Task, TaskGroup
    from xgpu.scheduling.reconciler import reconcile

    with get_engine().begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    run_migrations()

    now = utcnow()
    seed_t0 = time.perf_counter()
    with SessionLocal() as db:
        owner = User(
            login="bench_admin",
            email="bench@example.com",
            password="x",
            role=UserRole.ADMIN,
            is_active=True,
        )
        db.add(owner)
        db.flush()

        servers = [
            Server(
                name=f"bench-node-{i:04d}",
                user_id=owner.id,
                token_hash=f"bench-tok-{i:04d}",
                status=ServerStatus.ONLINE,
                last_heartbeat_at=now,
                capabilities=["batch-inference"],
                tasks_limit=4,
                gpu=[
                    {
                        "uuid": f"GPU-BENCH-{i:04d}",
                        "name": "RTX 4090",
                        "memory": 24576,
                    }
                ],
                cpu={"cores": 16},
                ram="65536",
            )
            for i in range(args.nodes)
        ]
        db.bulk_save_objects(servers)
        db.flush()

        jobs_batch = []
        for i in range(args.jobs):
            blocked = i < args.blocked_head
            vram = 80_000 if blocked else 8_000
            jobs_batch.append(
                Job(
                    id=f"bench-job-{i:06d}",
                    user_id=owner.id,
                    workload_type="batch-inference",
                    params={"ai_model_id": 1, "dataset_id": 1, "task": "embeddings", "device": "CUDA", "min_gpu_memory_mb": vram},
                    status=JobStatus.PENDING,
                    priority=10 if blocked else 0,
                    created_at=now - timedelta(milliseconds=args.jobs - i),
                )
            )
        db.bulk_save_objects(jobs_batch)
        db.flush()

        groups_batch = [
            TaskGroup(job_id=f"bench-job-{i:06d}", index=0, size=1)
            for i in range(args.jobs)
        ]
        db.bulk_save_objects(groups_batch)
        db.flush()

        gid_rows = db.execute(text("SELECT id, job_id FROM task_groups")).all()
        gid_by_job = {job_id: gid for gid, job_id in gid_rows}
        tasks_batch = [
            Task(
                job_id=f"bench-job-{i:06d}",
                group_id=gid_by_job[f"bench-job-{i:06d}"],
                index=0,
                spec={"device": "CUDA", "min_gpu_memory_mb": 80_000 if i < args.blocked_head else 8_000, "gpus": 1},
                status=TaskStatus.PENDING,
            )
            for i in range(args.jobs)
        ]
        db.bulk_save_objects(tasks_batch)
        db.commit()
    seed_s = time.perf_counter() - seed_t0

    pass_ms: list[float] = []
    placed_per_pass: list[int] = []
    prev_assigned = 0
    for tick in range(1, args.passes + 1):
        with SessionLocal() as db:
            t0 = time.perf_counter()
            reconcile(db, now + timedelta(seconds=tick))
            db.commit()
            elapsed = (time.perf_counter() - t0) * 1000.0
            assigned = db.query(Task).filter(Task.status == TaskStatus.ASSIGNED).count()
            pass_ms.append(round(elapsed, 2))
            placed_per_pass.append(assigned - prev_assigned)
            prev_assigned = assigned

    ordered = sorted(pass_ms)
    p50 = ordered[len(ordered) // 2]
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    report = {
        "nodes": args.nodes,
        "jobs": args.jobs,
        "blocked_head": args.blocked_head,
        "passes": args.passes,
        "seed_seconds": round(seed_s, 2),
        "total_placed": prev_assigned,
        "placed_per_pass": placed_per_pass,
        "pass_ms": pass_ms,
        "p50_ms": p50,
        "p95_ms": p95,
        "max_ms": max(pass_ms),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
