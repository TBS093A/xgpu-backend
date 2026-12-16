"""Project resource quotas: reserving, releasing and lowering limits (``xgpu.quotas_policy``).

A project without a configured quota has no limits. At submit, a quota limits the number of
active jobs and the GPU-hours, and refuses a task group that needs more than a limit at once; how
much the project holds at once is the scheduler's check (``test_project_quota_enforcement.py``).
Each limit is checked at its boundary: a demand that lands exactly on the limit is accepted and
one unit more is refused, naming the resource.
"""

from __future__ import annotations

import pytest

from xgpu.db import SessionLocal
from xgpu.quotas_policy import (
    LimitReductionPolicy,
    ProjectQuotaReservation,
    ProjectResourceQuota,
    QuotaDemand,
    QuotaExceededError,
    mark_reservation_running,
    quota_summary,
    release_project_quota,
    reserve_project_quota,
    update_project_quota,
)


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


@pytest.fixture
def unlimited_projects(api):
    headers = api.user("quota_owner")
    org = api.client.post("/organizations", headers=headers, json={"name": "Quota Org", "slug": "quota-org"})
    assert org.status_code == 201, org.text

    def make(slug: str) -> int:
        resp = api.client.post(
            f"/organizations/{org.json()['id']}/projects", headers=headers, json={"name": slug, "slug": slug}
        )
        assert resp.status_code == 201, resp.text
        return resp.json()["id"]

    return make


@pytest.fixture
def projects(db, unlimited_projects):
    """Projects with a quota at its default limits."""

    def make(slug: str) -> int:
        project_id = unlimited_projects(slug)
        update_project_quota(db, project_id=project_id)
        return project_id

    return make


@pytest.fixture
def project(projects):
    return projects("training")


def _demand(gpus: int = 0, cpu: float = 0.0, ram: int = 0, hours: float = 0.0) -> QuotaDemand:
    return QuotaDemand(gpus=gpus, cpu_cores=cpu, ram_mb=ram, estimated_gpu_hours=hours)


# --- Gang demand --------------------------------------------------------------------------------


def test_a_gang_demands_the_sum_of_its_tasks():
    demand = QuotaDemand.for_gang(gang_size=3, gpus_per_task=2, cpu_per_task=4.5, ram_mb_per_task=1000, estimated_hours=1.5)

    assert demand == QuotaDemand(gpus=6, cpu_cores=13.5, ram_mb=3000, estimated_gpu_hours=9.0)


def test_a_gang_is_at_least_one_task_and_negative_amounts_count_as_zero():
    assert QuotaDemand.for_gang(gang_size=0, gpus_per_task=1, cpu_per_task=2, ram_mb_per_task=3) == QuotaDemand(
        gpus=1, cpu_cores=2.0, ram_mb=3, estimated_gpu_hours=0.0
    )
    assert QuotaDemand.for_gang(
        gang_size=2, gpus_per_task=-1, cpu_per_task=-1, ram_mb_per_task=-1, estimated_hours=-1
    ) == QuotaDemand(gpus=0, cpu_cores=0.0, ram_mb=0, estimated_gpu_hours=0.0)
    assert QuotaDemand.for_gang(gang_size=2, gpus_per_task=1, cpu_per_task=0, ram_mb_per_task=0).estimated_gpu_hours == 0.0


# --- Reserving ----------------------------------------------------------------------------------


def test_a_project_without_a_quota_is_not_limited(db, unlimited_projects):
    project = unlimited_projects("free")

    assert reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=1000, hours=1e6)) is None

    assert db.get(ProjectResourceQuota, project) is None
    assert db.query(ProjectQuotaReservation).filter_by(job_id="j1").count() == 0


def test_setting_one_limit_creates_the_quota_with_defaults_for_the_rest(db, unlimited_projects):
    project = unlimited_projects("training")

    update_project_quota(db, project_id=project, max_gpus=2)
    res = reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=2, cpu=4.0, ram=512))

    assert (res.project_id, res.job_id, res.gpus, res.cpu_cores, res.ram_mb) == (project, "j1", 2, 4.0, 512)
    assert (res.active, res.is_running, res.released_at) == (True, False, None)
    assert res.created_at is not None
    quota = db.get(ProjectResourceQuota, project)
    assert (quota.max_gpus, quota.max_cpu_cores, quota.max_ram_mb, quota.max_concurrent_jobs, quota.max_gpu_hours) == (
        2,
        64.0,
        262144,
        16,
        1000.0,
    )
    assert (quota.used_gpu_hours, quota.guaranteed_min_gpus) == (0.0, 0)
    assert quota.limit_reduction_policy is LimitReductionPolicy.ALLOW_EXISTING_BLOCK_NEW


def test_reserving_the_same_job_twice_returns_the_first_reservation(db, project):
    first = reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=2))
    again = reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=5))

    assert again.id == first.id and again.gpus == 2
    assert quota_summary(db, project)["reserved"]["gpus"] == 2


@pytest.mark.parametrize(
    ("limits", "fits", "one_more", "resource", "message"),
    [
        (
            {"max_gpus": 4},
            _demand(gpus=4),
            _demand(gpus=5),
            "gpus",
            r"GPU quota exceeded: a task group needs 5 GPUs at once > 4",
        ),
        (
            {"max_cpu_cores": 8.0},
            _demand(cpu=8.0),
            _demand(cpu=8.5),
            "cpu_cores",
            r"CPU quota exceeded: a task group needs 8\.5 cores at once > 8\.0",
        ),
        (
            {"max_ram_mb": 1024},
            _demand(ram=1024),
            _demand(ram=1025),
            "ram_mb",
            r"RAM quota exceeded: a task group needs 1025 MiB at once > 1024 MiB",
        ),
    ],
)
def test_a_task_group_up_to_the_limit_is_admitted_and_beyond_it_refused(
    db, project, limits, fits, one_more, resource, message
):
    update_project_quota(db, project_id=project, **limits)
    reserve_project_quota(db, project_id=project, job_id="fits", demand=fits)
    # What other jobs hold is the scheduler's check, not the submit's: a second one fits too.
    reserve_project_quota(db, project_id=project, job_id="fits-too", demand=fits)

    with pytest.raises(QuotaExceededError, match=rf"^Project {project} {message}$") as exc:
        reserve_project_quota(db, project_id=project, job_id="over", demand=one_more)

    assert exc.value.resource == resource
    assert exc.value.status_code == 429
    assert db.query(ProjectQuotaReservation).filter_by(job_id="over").count() == 0


def test_concurrent_jobs_are_limited(db, project):
    update_project_quota(db, project_id=project, max_concurrent_jobs=2)
    reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand())
    reserve_project_quota(db, project_id=project, job_id="j2", demand=_demand(), is_running=True)

    with pytest.raises(QuotaExceededError, match=rf"^Project {project} concurrent jobs quota exceeded \(3 > 2\)$") as exc:
        reserve_project_quota(db, project_id=project, job_id="j3", demand=_demand())

    assert exc.value.resource == "concurrent_jobs"


def test_estimated_gpu_hours_count_against_the_hours_already_used(db, project):
    update_project_quota(db, project_id=project, max_gpu_hours=10.0)
    reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=1, hours=4.0))
    release_project_quota(db, job_id="j1", gpu_hours_consumed=4.0)
    reserve_project_quota(db, project_id=project, job_id="j2", demand=_demand(gpus=1, hours=6.0))

    with pytest.raises(QuotaExceededError, match=rf"^Project {project} GPU-hours quota exceeded \(10\.50 of 10\.00\)$") as exc:
        reserve_project_quota(db, project_id=project, job_id="j3", demand=_demand(gpus=1, hours=6.5))

    assert exc.value.resource == "gpu_hours"


def test_used_up_gpu_hours_refuse_gpu_jobs_but_not_cpu_jobs(db, project):
    update_project_quota(db, project_id=project, max_gpu_hours=10.0)
    reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=1))
    release_project_quota(db, job_id="j1", gpu_hours_consumed=10.0)

    with pytest.raises(QuotaExceededError, match=rf"^Project {project} GPU-hours quota exceeded \(10\.00 of 10\.00\)$"):
        reserve_project_quota(db, project_id=project, job_id="gpu", demand=_demand(gpus=1))

    assert reserve_project_quota(db, project_id=project, job_id="cpu", demand=_demand(cpu=4.0)) is not None


def test_running_and_waiting_jobs_count_against_concurrent_jobs_but_not_their_gpus(db, project):
    update_project_quota(db, project_id=project, max_gpus=4, max_concurrent_jobs=3)
    reserve_project_quota(db, project_id=project, job_id="run", demand=_demand(gpus=4), is_running=True)
    reserve_project_quota(db, project_id=project, job_id="wait", demand=_demand(gpus=4))

    reserve_project_quota(db, project_id=project, job_id="third", demand=_demand(gpus=4))
    with pytest.raises(QuotaExceededError) as exc:
        reserve_project_quota(db, project_id=project, job_id="fourth", demand=_demand())

    assert exc.value.resource == "concurrent_jobs"


def test_released_reservations_and_other_projects_do_not_count(db, projects):
    mine, other = projects("mine"), projects("other")
    update_project_quota(db, project_id=mine, max_concurrent_jobs=1)
    reserve_project_quota(db, project_id=mine, job_id="old", demand=_demand(gpus=4))
    release_project_quota(db, job_id="old")
    reserve_project_quota(db, project_id=other, job_id="theirs", demand=_demand(gpus=8))

    reserve_project_quota(db, project_id=mine, job_id="new", demand=_demand(gpus=4))

    assert quota_summary(db, mine)["reserved"] == {"gpus": 4, "cpu_cores": 0.0, "ram_mb": 0, "concurrent_jobs": 1}


# --- Running and releasing ----------------------------------------------------------------------


def test_a_running_job_moves_from_reserved_to_used_jobs(db, project):
    reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=2, cpu=1.5, ram=100))
    before = quota_summary(db, project)

    mark_reservation_running(db, "j1")
    mark_reservation_running(db, "unknown")
    db.flush()
    after = quota_summary(db, project)

    assert before["reserved"] == {"gpus": 2, "cpu_cores": 1.5, "ram_mb": 100, "concurrent_jobs": 1}
    assert before["used"] == {"gpus": 0, "cpu_cores": 0.0, "ram_mb": 0, "concurrent_jobs": 0, "gpu_hours": 0.0}
    # GPUs, CPU and RAM in use are what the job's attempts hold; it has none here.
    assert after["used"] == {"gpus": 0, "cpu_cores": 0.0, "ram_mb": 0, "concurrent_jobs": 1, "gpu_hours": 0.0}
    assert after["reserved"] == {"gpus": 0, "cpu_cores": 0.0, "ram_mb": 0, "concurrent_jobs": 0}


def test_a_released_reservation_records_the_gpu_hours_it_used(db, project):
    res = reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=1))

    release_project_quota(db, job_id="j1", gpu_hours_consumed=2.25)
    release_project_quota(db, job_id="j1", gpu_hours_consumed=100.0)  # already released: nothing happens
    release_project_quota(db, job_id="unknown", gpu_hours_consumed=100.0)

    assert (res.active, res.released_at is not None) == (False, True)
    assert db.get(ProjectResourceQuota, project).used_gpu_hours == 2.25
    reserve_project_quota(db, project_id=project, job_id="j2", demand=_demand())
    release_project_quota(db, job_id="j2", gpu_hours_consumed=0.0)
    assert db.get(ProjectResourceQuota, project).used_gpu_hours == 2.25


def test_releasing_with_negative_hours_does_not_refund_them(db, project):
    reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand())
    release_project_quota(db, job_id="j1", gpu_hours_consumed=-5.0)

    assert db.get(ProjectResourceQuota, project).used_gpu_hours == 0.0


# --- Changing limits ----------------------------------------------------------------------------


def test_every_limit_can_be_changed(db, project):
    quota, preempt = update_project_quota(
        db,
        project_id=project,
        max_gpus=2,
        max_cpu_cores=3.5,
        max_ram_mb=4096,
        max_concurrent_jobs=5,
        max_gpu_hours=6.0,
        guaranteed_min_gpus=2,
        limit_reduction_policy=LimitReductionPolicy.PREEMPT_EXCESS,
    )

    assert preempt == []
    assert (
        quota.max_gpus,
        quota.max_cpu_cores,
        quota.max_ram_mb,
        quota.max_concurrent_jobs,
        quota.max_gpu_hours,
        quota.guaranteed_min_gpus,
        quota.limit_reduction_policy,
    ) == (2, 3.5, 4096, 5, 6.0, 2, LimitReductionPolicy.PREEMPT_EXCESS)


def test_changing_one_limit_keeps_the_others(db, project):
    update_project_quota(db, project_id=project, max_gpus=3, guaranteed_min_gpus=1)
    stamp = db.get(ProjectResourceQuota, project).updated_at

    quota, _ = update_project_quota(db, project_id=project, max_ram_mb=100)

    assert (quota.max_gpus, quota.guaranteed_min_gpus, quota.max_ram_mb, quota.max_cpu_cores) == (3, 1, 100, 64.0)
    assert quota.limit_reduction_policy is LimitReductionPolicy.ALLOW_EXISTING_BLOCK_NEW
    assert quota.updated_at > stamp


def test_the_guaranteed_minimum_cannot_exceed_the_gpu_limit(db, project):
    update_project_quota(db, project_id=project, max_gpus=2)

    with pytest.raises(ValueError, match="^guaranteed_min_gpus cannot exceed max_gpus$"):
        update_project_quota(db, project_id=project, guaranteed_min_gpus=3)
    quota, _ = update_project_quota(db, project_id=project, max_gpus=4, guaranteed_min_gpus=4)
    assert quota.guaranteed_min_gpus == 4


def _three_jobs_of_two_gpus(db, project):
    for job in ("j1", "j2", "j3"):
        reserve_project_quota(db, project_id=project, job_id=job, demand=_demand(gpus=2))
    db.flush()


def test_lowering_a_limit_by_default_keeps_admitted_jobs_and_refuses_groups_over_it(db, project):
    _three_jobs_of_two_gpus(db, project)

    _, preempt = update_project_quota(db, project_id=project, max_gpus=1)

    assert preempt == []
    assert db.query(ProjectQuotaReservation).filter_by(project_id=project, active=True).count() == 3
    with pytest.raises(QuotaExceededError):
        reserve_project_quota(db, project_id=project, job_id="j4", demand=_demand(gpus=2))
    reserve_project_quota(db, project_id=project, job_id="j5", demand=_demand(gpus=1))


@pytest.mark.parametrize(
    ("limits", "preempted"),
    [
        ({"max_gpus": 3}, ["j3", "j2"]),
        ({"max_gpus": 4}, ["j3"]),  # down to exactly the limit, no further
        ({"max_gpus": 6}, []),
        ({"max_concurrent_jobs": 2}, ["j3"]),
        ({"max_concurrent_jobs": 1}, ["j3", "j2"]),
        ({"max_gpus": 0}, ["j3", "j2", "j1"]),
    ],
)
def test_preempt_excess_names_the_newest_jobs_until_the_project_fits(db, project, limits, preempted):
    _three_jobs_of_two_gpus(db, project)

    _, preempt = update_project_quota(
        db, project_id=project, limit_reduction_policy=LimitReductionPolicy.PREEMPT_EXCESS, **limits
    )

    assert preempt == preempted


def test_preempt_excess_ignores_released_jobs_and_other_projects(db, projects):
    mine, other = projects("mine"), projects("other")
    reserve_project_quota(db, project_id=other, job_id="theirs", demand=_demand(gpus=8))
    _three_jobs_of_two_gpus(db, mine)
    release_project_quota(db, job_id="j3")

    _, preempt = update_project_quota(
        db, project_id=mine, max_gpus=2, limit_reduction_policy=LimitReductionPolicy.PREEMPT_EXCESS
    )

    assert preempt == ["j2"]


# --- Summary ------------------------------------------------------------------------------------


def test_a_project_without_a_quota_shows_no_limits(db, unlimited_projects):
    project = unlimited_projects("free")
    unlimited = {"gpus": None, "cpu_cores": None, "ram_mb": None, "concurrent_jobs": None, "gpu_hours": None}

    assert quota_summary(db, project) == {
        "project_id": project,
        "limit": unlimited,
        "guaranteed_min_gpus": 0,
        "limit_reduction_policy": "ALLOW_EXISTING_BLOCK_NEW",
        "used": {"gpus": 0, "cpu_cores": 0.0, "ram_mb": 0, "concurrent_jobs": 0, "gpu_hours": 0.0},
        "reserved": {"gpus": 0, "cpu_cores": 0.0, "ram_mb": 0, "concurrent_jobs": 0},
        "available": unlimited,
    }
    assert db.get(ProjectResourceQuota, project) is None  # reading does not create one


def test_the_summary_splits_running_and_waiting_jobs_and_never_shows_negative_availability(db, project):
    update_project_quota(
        db,
        project_id=project,
        max_gpus=4,
        max_cpu_cores=10.0,
        max_ram_mb=1000,
        max_concurrent_jobs=4,
        max_gpu_hours=5.0,
        guaranteed_min_gpus=1,
    )
    reserve_project_quota(db, project_id=project, job_id="run", demand=_demand(gpus=1, cpu=2.0, ram=100), is_running=True)
    reserve_project_quota(db, project_id=project, job_id="wait", demand=_demand(gpus=2, cpu=3.0, ram=200))
    release_project_quota(db, job_id="run", gpu_hours_consumed=1.23456)
    reserve_project_quota(db, project_id=project, job_id="run2", demand=_demand(gpus=1, cpu=1.0, ram=300), is_running=True)
    db.flush()

    summary = quota_summary(db, project)

    assert summary["limit"] == {"gpus": 4, "cpu_cores": 10.0, "ram_mb": 1000, "concurrent_jobs": 4, "gpu_hours": 5.0}
    assert summary["guaranteed_min_gpus"] == 1
    assert summary["used"] == {"gpus": 0, "cpu_cores": 0.0, "ram_mb": 0, "concurrent_jobs": 1, "gpu_hours": 1.2346}
    assert summary["reserved"] == {"gpus": 2, "cpu_cores": 3.0, "ram_mb": 200, "concurrent_jobs": 1}
    assert summary["available"] == {"gpus": 4, "cpu_cores": 10.0, "ram_mb": 1000, "concurrent_jobs": 2, "gpu_hours": 3.7654}

    update_project_quota(db, project_id=project, max_gpus=1, max_cpu_cores=1.0, max_ram_mb=10, max_concurrent_jobs=1, max_gpu_hours=1.0)
    assert quota_summary(db, project)["available"] == {
        "gpus": 1,
        "cpu_cores": 1.0,
        "ram_mb": 10,
        "concurrent_jobs": 0,
        "gpu_hours": 0.0,
    }
