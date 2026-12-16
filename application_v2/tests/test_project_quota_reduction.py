"""Project resource quotas: admission of gangs, limit reductions and the quota API."""

from __future__ import annotations

import pytest
from xgpu.db import SessionLocal
from xgpu.quotas_policy import (
    LimitReductionPolicy,
    QuotaDemand,
    QuotaExceededError,
    mark_reservation_running,
    quota_summary,
    release_project_quota,
    reserve_project_quota,
    update_project_quota,
)


def test_project_resource_quotas_admit_gangs_and_apply_the_reduction_policy(api) -> None:
    admin_headers = api.user("quota_admin")
    org = api.client.post(
        "/organizations",
        headers=admin_headers,
        json={"name": "Quota Org S02", "slug": "quota-org-s02"},
    )
    assert org.status_code == 201, org.text
    proj = api.client.post(
        f"/organizations/{org.json()['id']}/projects",
        headers=admin_headers,
        json={"name": "Training Quota Project", "slug": "training-quota-s02"},
    )
    assert proj.status_code == 201, proj.text
    project_id = proj.json()["id"]

    # Configure strict resource-measured quota via REST API (separate from credits & guaranteed_min)
    put_resp = api.client.put(
        f"/projects/{project_id}/quotas",
        headers=admin_headers,
        json={
            "max_gpus": 4,
            "max_cpu_cores": 32.0,
            "max_ram_mb": 131072,
            "max_concurrent_jobs": 3,
            "max_gpu_hours": 100.0,
            "guaranteed_min_gpus": 1,
            "limit_reduction_policy": "ALLOW_EXISTING_BLOCK_NEW",
        },
    )
    assert put_resp.status_code == 200, put_resp.text

    with SessionLocal() as db:
        # A 2-node gang of 2 GPUs per task needs 4 GPUs at once: it fits the limit of 4.
        gang_demand = QuotaDemand.for_gang(
            gang_size=2, gpus_per_task=2, cpu_per_task=8.0, ram_mb_per_task=32768, estimated_hours=2.0
        )
        assert gang_demand.gpus == 4
        reserve_project_quota(db, project_id=project_id, job_id="gang-job-1", demand=gang_demand)
        mark_reservation_running(db, "gang-job-1")

        # Another job is admitted: whether it may start next to the gang is the scheduler's check.
        reserve_project_quota(
            db, project_id=project_id, job_id="small-job-2", demand=QuotaDemand(gpus=1, cpu_cores=4.0, ram_mb=16384)
        )
        # A gang that needs more than the limit at once could never start: refused at submit.
        with pytest.raises(QuotaExceededError) as exc_info:
            reserve_project_quota(
                db, project_id=project_id, job_id="huge-job-3", demand=QuotaDemand(gpus=5, cpu_cores=0, ram_mb=0)
            )
        assert exc_info.value.resource == "gpus"
        db.commit()

    # API exposes exact used / reserved / limit / available breakdown
    get_resp = api.client.get(f"/projects/{project_id}/quotas", headers=admin_headers)
    assert get_resp.status_code == 200, get_resp.text
    body = get_resp.json()
    assert body["limit"]["gpus"] == 4
    assert body["used"]["concurrent_jobs"] == 1
    assert body["reserved"]["concurrent_jobs"] == 1 and body["reserved"]["gpus"] == 1
    assert body["available"]["concurrent_jobs"] == 1
    assert body["available"]["gpus"] == 4  # no attempt holds a GPU yet
    assert body["guaranteed_min_gpus"] == 1

    # Lowering limit with PREEMPT_EXCESS explicitly identifies excess jobs to preempt, newest first
    with SessionLocal() as db:
        _q, preempt_ids = update_project_quota(
            db,
            project_id=project_id,
            max_gpus=2,
            guaranteed_min_gpus=1,
            limit_reduction_policy=LimitReductionPolicy.PREEMPT_EXCESS,
        )
        assert preempt_ids == ["small-job-2", "gang-job-1"]
        release_project_quota(db, job_id="gang-job-1", gpu_hours_consumed=3.5)
        release_project_quota(db, job_id="small-job-2")
        db.commit()

        summary = quota_summary(db, project_id)
        assert summary["used"]["concurrent_jobs"] == 0
        assert summary["used"]["gpu_hours"] == pytest.approx(3.5)
        assert summary["available"]["gpus"] == 2
