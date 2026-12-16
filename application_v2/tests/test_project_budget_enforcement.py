"""Hard project budgets: atomic reservation at submit, release, and scheduler enforcement."""

from __future__ import annotations

import concurrent.futures
import threading
from datetime import datetime
from decimal import Decimal
from xgpu.billing.models import AllocationUsage, ProjectBudget
from xgpu.db import unit_of_work
from xgpu.jobs.domain import AttemptStatus
from xgpu.jobs.models import Attempt, Job


def _create_project(client, headers: dict, org_name: str, proj_name: str) -> int:
    org = client.post(
        "/organizations",
        json={"name": org_name, "slug": org_name.lower().replace(" ", "-")},
        headers=headers,
    )
    assert org.status_code in (200, 201), org.text
    proj = client.post(
        f"/organizations/{org.json()['id']}/projects",
        json={"name": proj_name, "slug": proj_name.lower().replace(" ", "-")},
        headers=headers,
    )
    assert proj.status_code in (200, 201), proj.text
    return proj.json()["id"]


def test_concurrent_job_submits_honor_hard_budget_atomically_and_release_on_cancel(api, client):
    """Two simultaneous POST /jobs against a tight hard budget: exactly 1 succeeds (201) and 1 gets 402."""
    alice = api.user("budget_race_alice")
    proj_id = _create_project(client, alice, "BudgetRaceOrg", "BudgetRaceProj")
    model = api.blend_model(alice)

    # Default expected cost for 1 GPU + 1 CPU core for 1h is 0.4000 (gpu_hour=0.35 + cpu_hour=0.05) or similar;
    # query the exact estimate so the hard_limit fits strictly 1 job and rejects the 2nd.
    est = client.post(
        "/billing/estimate",
        json={"gpu_count": 1, "cpu_cores": 1.0, "estimated_hours": 1.0},
        headers=alice,
    )
    assert est.status_code == 200, est.text
    one_job_cost = Decimal(est.json()["expected_cost"])
    hard_limit = (one_job_cost * Decimal("1.50")).quantize(Decimal("0.0001"))

    bud = client.put(
        f"/projects/{proj_id}/budget",
        json={
            "soft_limit": str(one_job_cost),
            "hard_limit": str(hard_limit),
            "exceeded_policy": "BLOCK_NEW_JOBS",
        },
        headers=alice,
    )
    assert bud.status_code == 200, bud.text

    barrier = threading.Barrier(2)

    def _submit(idx: int):
        barrier.wait(timeout=5)
        return client.post(
            "/jobs",
            json={
                "workload_type": "blender-render",
                "project_id": proj_id,
                "params": {"model_id": model["id"], "frame_start": 1, "frame_end": 1, "frames_per_task": 1},
            },
            headers=alice,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_submit, i) for i in range(2)]
        responses = [f.result(timeout=10) for f in futs]

    statuses = sorted(r.status_code for r in responses)
    assert statuses == [201, 402], [(r.status_code, r.text) for r in responses]
    winner = next(r.json() for r in responses if r.status_code == 201)

    with unit_of_work() as db:
        b = db.query(ProjectBudget).filter(ProjectBudget.project_id == proj_id).one()
        assert Decimal(b.reserved_amount) == one_job_cost

    # Cancelling the winning job releases its budget reservation -> next submit succeeds!
    cancel_resp = client.post(f"/jobs/{winner['id']}/cancel", headers=alice)
    assert cancel_resp.status_code == 200, cancel_resp.text

    with unit_of_work() as db:
        b = db.query(ProjectBudget).filter(ProjectBudget.project_id == proj_id).one()
        assert Decimal(b.reserved_amount) == Decimal("0.0000")

    retry_submit = client.post(
        "/jobs",
        json={
            "workload_type": "blender-render",
            "project_id": proj_id,
            "params": {"model_id": model["id"], "frame_start": 1, "frame_end": 1, "frames_per_task": 1},
        },
        headers=alice,
    )
    assert retry_submit.status_code == 201, retry_submit.text


def test_scheduler_enforces_hard_budget_checkpoint_and_stop(api, client):
    """Scheduler reconciler evaluates project budgets and requests graceful checkpoint stop when hard limit is hit."""
    alice = api.user("budget_sched_alice")
    proj_id = _create_project(client, alice, "BudgetSchedOrg", "BudgetSchedProj")
    srv = api.server(alice, name="sched-budget-gpu", gpu_memory_mb=24_000)
    model = api.blend_model(alice)

    bud = client.put(
        f"/projects/{proj_id}/budget",
        json={
            "soft_limit": "5.0000",
            "hard_limit": "10.0000",
            "exceeded_policy": "CHECKPOINT_AND_STOP",
        },
        headers=alice,
    )
    assert bud.status_code == 200, bud.text

    job_resp = client.post(
        "/jobs",
        json={
            "workload_type": "blender-render",
            "project_id": proj_id,
            "params": {"model_id": model["id"], "frame_start": 1, "frame_end": 1, "frames_per_task": 1},
        },
        headers=alice,
    )
    assert job_resp.status_code == 201, job_resp.text
    job_id = job_resp.json()["id"]

    api.schedule()
    (assignment,) = api.heartbeat(srv)["assignments"]
    attempt_id = assignment["attempt_id"]
    api.event(srv, attempt_id, status="RUNNING")

    # Metered spend crosses hard limit (10.50 > 10.00)
    with unit_of_work() as db:
        job = db.get(Job, job_id)
        now = datetime.utcnow()
        db.add(
            AllocationUsage(
                attempt_id=attempt_id,
                job_id=job_id,
                project_id=proj_id,
                server_id=srv["id"],
                user_id=job.user_id,
                period_start=now,
                period_end=now,
                seconds=3600.0,
                allocated_gpus=1,
                allocated_cpu_cores=4.0,
                allocated_ram_mb=8192,
                user_charge=Decimal("10.5000"),
                provider_cost=Decimal("7.0000"),
                platform_margin=Decimal("3.5000"),
                created_at=now,
            )
        )

    # Running scheduler pass must automatically enforce CHECKPOINT_AND_STOP!
    api.schedule()
    with unit_of_work() as db:
        att = db.get(Attempt, attempt_id)
        assert att.status == AttemptStatus.CHECKPOINT_REQUESTED
