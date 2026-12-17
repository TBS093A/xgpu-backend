"""A project quota limit can be empty: no limit for that resource.

``PUT /projects/{id}/quotas`` keeps a limit that is left out and lifts one sent as null. A new
quota starts with every limit lifted, so setting one limit brings in no hidden defaults. Lifting a
limit keeps the count of GPU-hours used.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from xgpu import config
from xgpu.db import SessionLocal
from xgpu.quotas_policy import (
    UNCHANGED,
    LimitReductionPolicy,
    ProjectQuotaUsage,
    QuotaDemand,
    QuotaExceededError,
    release_project_quota,
    reserve_project_quota,
    update_project_quota,
)

NO_LIMITS = {"gpus": None, "cpu_cores": None, "ram_mb": None, "concurrent_jobs": None, "gpu_hours": None}


@pytest.fixture(autouse=True)
def allowed_images(monkeypatch):
    settings = replace(config.get_settings(), container_images=("python:3.12-slim",))
    monkeypatch.setattr("xgpu.workloads.container_batch.get_settings", lambda: settings)


@pytest.fixture
def alice(api):
    return api.user("lift_alice")


@pytest.fixture
def project(api, alice):
    org = api.organization(alice, "lift-org")
    resp = api.client.post(
        f"/organizations/{org['id']}/projects", json={"name": "Training", "slug": "training"}, headers=alice
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


def _put(api, headers, project_id, **limits):
    resp = api.client.put(f"/projects/{project_id}/quotas", json=limits, headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _submit(api, headers, project_id, *, tasks=1, gpu_count=1):
    params = {"image": "python:3.12-slim", "command": ["python", "-V"], "tasks": tasks, "gpu_count": gpu_count}
    return api.client.post(
        "/jobs", json={"workload_type": "container-batch", "project_id": project_id, "params": params}, headers=headers
    )


def _demand(gpus: int = 0, cpu: float = 0.0, ram: int = 0, hours: float = 0.0) -> QuotaDemand:
    return QuotaDemand(gpus=gpus, cpu_cores=cpu, ram_mb=ram, estimated_gpu_hours=hours)


# --- the API ------------------------------------------------------------------------------------


def test_setting_one_limit_leaves_the_others_empty(api, alice, project):
    summary = _put(api, alice, project, max_gpus=2)

    assert summary["limit"] == {**NO_LIMITS, "gpus": 2}
    assert summary["available"] == {**NO_LIMITS, "gpus": 2}


def test_a_limit_left_out_is_kept_and_a_null_one_is_lifted(api, alice, project):
    _put(api, alice, project, max_gpus=2, max_concurrent_jobs=3, max_ram_mb=1024)

    summary = _put(api, alice, project, max_gpus=None, max_ram_mb=2048)

    assert summary["limit"] == {**NO_LIMITS, "concurrent_jobs": 3, "ram_mb": 2048}
    assert summary["available"]["gpus"] is None and summary["available"]["concurrent_jobs"] == 3


def test_every_limit_can_be_lifted_at_once(api, alice, project):
    _put(api, alice, project, max_gpus=1, max_cpu_cores=1.0, max_ram_mb=1, max_concurrent_jobs=1, max_gpu_hours=1.0)

    summary = _put(
        api, alice, project, max_gpus=None, max_cpu_cores=None, max_ram_mb=None, max_concurrent_jobs=None, max_gpu_hours=None
    )

    assert summary["limit"] == NO_LIMITS and summary["available"] == NO_LIMITS
    for _ in range(2):
        assert _submit(api, alice, project, tasks=2, gpu_count=8).status_code == 201


def test_a_negative_limit_is_still_refused(api, alice, project):
    resp = api.client.put(f"/projects/{project}/quotas", json={"max_gpus": -1}, headers=alice)

    assert resp.status_code == 422


def test_a_lifted_gpu_limit_lets_a_task_of_any_size_in(api, alice, project):
    _put(api, alice, project, max_gpus=1)
    assert _submit(api, alice, project, gpu_count=2).status_code == 429

    _put(api, alice, project, max_gpus=None)

    assert _submit(api, alice, project, gpu_count=2).status_code == 201


def test_the_scheduler_places_any_number_of_gpus_when_the_limit_is_lifted(api, alice, project):
    _put(api, alice, project, max_gpus=1, max_concurrent_jobs=5)
    api.server(alice, capabilities=("container-batch",), tasks_limit=3, gpu_count=3)
    _put(api, alice, project, max_gpus=None)
    _submit(api, alice, project, tasks=3)

    assert api.schedule().assigned == 3


# --- the rules ----------------------------------------------------------------------------------


def test_lifting_a_limit_keeps_the_gpu_hours_used(db, project):
    update_project_quota(db, project_id=project, max_gpu_hours=10.0)
    reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=1))
    release_project_quota(db, job_id="j1", gpu_hours_consumed=10.0)

    quota, _ = update_project_quota(db, project_id=project, max_gpu_hours=None)
    assert quota.used_gpu_hours == 10.0
    assert reserve_project_quota(db, project_id=project, job_id="gpu", demand=_demand(gpus=1, hours=1e6)) is not None

    update_project_quota(db, project_id=project, max_gpu_hours=10.0)
    with pytest.raises(QuotaExceededError, match="GPU-hours quota exceeded"):
        reserve_project_quota(db, project_id=project, job_id="gpu2", demand=_demand(gpus=1))


def test_unchanged_is_the_default_and_none_lifts(db, project):
    update_project_quota(db, project_id=project, max_gpus=4, max_cpu_cores=2.0)

    quota, _ = update_project_quota(db, project_id=project, max_gpus=UNCHANGED, max_cpu_cores=None)

    assert (quota.max_gpus, quota.max_cpu_cores, quota.max_ram_mb) == (4, None, None)


@pytest.mark.parametrize(
    ("limits", "demand", "allowed"),
    [
        ({}, _demand(gpus=100, cpu=1000.0, ram=10**7), True),
        ({"max_gpus": 2}, _demand(gpus=2, cpu=1000.0, ram=10**7), True),
        ({"max_gpus": 2}, _demand(gpus=3), False),
        ({"max_cpu_cores": 2.0}, _demand(gpus=100, cpu=2.0), True),
        ({"max_cpu_cores": 2.0}, _demand(cpu=2.5), False),
        ({"max_ram_mb": 100}, _demand(gpus=100, ram=100), True),
        ({"max_ram_mb": 100}, _demand(ram=101), False),
    ],
)
def test_the_scheduler_checks_only_the_limits_that_are_set(db, project, limits, demand, allowed):
    update_project_quota(db, project_id=project, **limits)
    db.flush()

    usage = ProjectQuotaUsage(db, [project])

    assert usage.allows(project, demand) is allowed
    assert (usage.pending_decision(project, demand, gang_size=1) is None) is allowed


def test_the_quota_reason_says_no_limit_for_a_lifted_one(db, project):
    update_project_quota(db, project_id=project, max_gpus=1)
    db.flush()

    decision = ProjectQuotaUsage(db, [project]).pending_decision(project, _demand(gpus=2), gang_size=2)

    assert decision.detail == (
        f"Project {project} quota: holds 0/1 GPUs, 0/no limit CPU cores, 0/no limit MiB; "
        "this group needs 2 GPUs, 0 cores, 0 MiB"
    )


def test_a_guaranteed_minimum_needs_no_gpu_limit(db, project):
    quota, _ = update_project_quota(db, project_id=project, guaranteed_min_gpus=4)

    assert (quota.max_gpus, quota.guaranteed_min_gpus) == (None, 4)


@pytest.mark.parametrize(
    ("limits", "preempted"),
    [
        ({"max_concurrent_jobs": 2}, ["j3"]),  # GPUs are not limited: only the job count matters
        ({"max_gpus": 4}, ["j3"]),  # jobs are not limited: only the GPUs matter
        ({}, []),
    ],
)
def test_preempt_excess_ignores_lifted_limits(db, project, limits, preempted):
    update_project_quota(db, project_id=project)  # a quota with nothing limited
    for job in ("j1", "j2", "j3"):
        reserve_project_quota(db, project_id=project, job_id=job, demand=_demand(gpus=2))
    db.flush()

    _, preempt = update_project_quota(
        db, project_id=project, limit_reduction_policy=LimitReductionPolicy.PREEMPT_EXCESS, **limits
    )

    assert preempt == preempted
