"""How project quotas count: resources held by running attempts, GPU-hours, what one scheduling
pass may still start, the quota summary, and the row lock that serialises a project's admissions.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from xgpu import config
from xgpu.db import SessionLocal
from xgpu.jobs.models import Attempt
from xgpu.quotas_policy import (
    ProjectQuotaReservation,
    ProjectQuotaUsage,
    QuotaDemand,
    configured_quota,
    gpu_hours_used,
    held_resources,
    mark_reservation_running,
    quota_summary,
    release_project_quota,
    reserve_project_quota,
    update_project_quota,
)
from xgpu.scheduling.selectors import PendingReason


@pytest.fixture(autouse=True)
def allowed_images(monkeypatch):
    settings = replace(config.get_settings(), container_images=("python:3.12-slim",))
    monkeypatch.setattr("xgpu.workloads.container_batch.get_settings", lambda: settings)


@pytest.fixture
def alice(api):
    return api.user("accounting_alice")


@pytest.fixture
def project(api, alice):
    org = api.organization(alice, "accounting-org")
    resp = api.client.post(
        f"/organizations/{org['id']}/projects", json={"name": "Accounting", "slug": "accounting"}, headers=alice
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _limit(project_id, **limits):
    with SessionLocal() as db:
        update_project_quota(db, project_id=project_id, **limits)
        db.commit()


def _demand(gpus=0, cpu_cores=0.0, ram_mb=0):
    return QuotaDemand(gpus=gpus, cpu_cores=cpu_cores, ram_mb=ram_mb)


def _running_attempts(api, headers, project_id, count):
    """``count`` one-GPU container jobs of the project, assigned to Alice's node; their attempt ids."""
    node = api.server(headers, tasks_limit=count, capabilities=("container-batch",))
    for _ in range(count):
        params = {"image": "python:3.12-slim", "command": ["python", "-V"], "tasks": 1, "gpu_count": 1}
        resp = api.client.post(
            "/jobs", json={"workload_type": "container-batch", "project_id": project_id, "params": params}, headers=headers
        )
        assert resp.status_code == 201, resp.text
    api.schedule()
    attempts = [a["attempt_id"] for a in api.heartbeat(node)["assignments"]]
    assert len(attempts) == count
    return node, attempts


def _allocate(attempt_id, *, cpu_cores, ram_mb):
    with SessionLocal() as db:
        attempt = db.get(Attempt, attempt_id)
        attempt.allocated_cpu_cores, attempt.allocated_ram_mb = cpu_cores, ram_mb
        db.commit()


# --- held resources and the summary --------------------------------------------------------------


def test_a_project_holds_what_its_active_attempts_were_given(api, alice, project):
    node, (first, second, done) = _running_attempts(api, alice, project, 3)
    _allocate(first, cpu_cores=1.5, ram_mb=1000)
    _allocate(second, cpu_cores=0.0, ram_mb=0)
    _allocate(done, cpu_cores=4.0, ram_mb=8000)
    api.event(node, done, status="SUCCEEDED")  # a finished attempt holds nothing

    with SessionLocal() as db:
        assert held_resources(db, [project]) == {project: _demand(gpus=2, cpu_cores=1.5, ram_mb=1000)}


def test_what_is_available_never_drops_below_zero_after_a_limit_is_lowered(api, alice, project):
    _node, (attempt,) = _running_attempts(api, alice, project, 1)
    _allocate(attempt, cpu_cores=1.5, ram_mb=1000)
    _limit(project, max_gpus=4, max_cpu_cores=1.0, max_ram_mb=500)  # below what the project holds

    with SessionLocal() as db:
        summary = quota_summary(db, project)

    assert summary["available"]["cpu_cores"] == 0.0
    assert summary["available"]["ram_mb"] == 0
    assert summary["limit_reduction_policy"] == "ALLOW_EXISTING_BLOCK_NEW"


# --- GPU-hours -----------------------------------------------------------------------------------


def _attempt(gpus, started=None, finished=None):
    return SimpleNamespace(
        allocated_gpu_uuids=[f"GPU-{i}" for i in range(gpus)], started_at=started, finished_at=finished
    )


def test_gpu_hours_are_gpus_times_the_time_each_attempt_ran():
    now = datetime(2026, 1, 1, 12, 0)
    attempts = [
        _attempt(2, started=now - timedelta(hours=3), finished=now - timedelta(hours=2, minutes=30)),  # 2 x 0.5 h
        _attempt(1, started=None),  # assigned, never started
        _attempt(0, started=now - timedelta(hours=5)),  # no GPU
        _attempt(1, started=now - timedelta(hours=1, minutes=30)),  # still running: until now
        _attempt(3, started=now, finished=now - timedelta(minutes=1)),  # clock skew: counts nothing
    ]
    assert gpu_hours_used(attempts, now) == pytest.approx(2.5, abs=1e-9)
    assert gpu_hours_used(attempts[:1], now) == pytest.approx(1.0, abs=1e-9)


# --- one scheduling pass -------------------------------------------------------------------------


def test_cpu_cores_that_add_up_to_the_limit_fit_despite_floating_point(project):
    _limit(project, max_cpu_cores=0.3)
    with SessionLocal() as db:
        usage = ProjectQuotaUsage(db, [project])
        usage.take(project, _demand(cpu_cores=0.1))
        assert usage.allows(project, _demand(cpu_cores=0.2))  # 0.1 + 0.2 == 0.30000000000000004


def test_what_a_pass_starts_counts_against_the_ram_left_for_the_next_group(project):
    _limit(project, max_ram_mb=1000)
    with SessionLocal() as db:
        usage = ProjectQuotaUsage(db, [project])
        usage.take(project, _demand(ram_mb=600))
        assert not usage.allows(project, _demand(ram_mb=600))
        assert usage.allows(project, _demand(ram_mb=400))


def test_a_gang_over_the_quota_waits_with_a_quota_decision(project):
    _limit(project, max_gpus=1, max_cpu_cores=8, max_ram_mb=4096)
    with SessionLocal() as db:
        decision = ProjectQuotaUsage(db, [project]).pending_decision(project, _demand(gpus=2), gang_size=2)

    assert decision.schedulable is False
    assert decision.quota_blocked is True
    assert (decision.pending_reason, decision.gang_size) == (PendingReason.QUOTA, 2)
    assert "holds 0/1 GPUs, 0/8 CPU cores, 0/4096 MiB" in decision.detail


# --- reservations --------------------------------------------------------------------------------


def test_marking_a_job_running_marks_only_its_own_reservation(project):
    _limit(project, max_gpus=4)
    with SessionLocal() as db:
        reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=1))
        reserve_project_quota(db, project_id=project, job_id="j2", demand=_demand(gpus=1))
        mark_reservation_running(db, "j2")
        db.flush()
        running = {r.job_id: r.is_running for r in db.query(ProjectQuotaReservation)}
    assert running == {"j1": False, "j2": True}


# --- the quota row lock --------------------------------------------------------------------------


def _waits_for_the_quota_lock(project, change):
    """``change(db)`` blocks while another transaction holds the project's quota row."""
    with SessionLocal() as holder, SessionLocal() as db:
        assert configured_quota(holder, project, lock=True) is not None
        db.execute(text("SET LOCAL lock_timeout = '1s'"))
        with pytest.raises(OperationalError, match="lock timeout"):
            change(db)
        holder.rollback()


def test_admissions_of_one_project_wait_for_each_other(project):
    _limit(project, max_concurrent_jobs=1)
    _waits_for_the_quota_lock(
        project, lambda db: reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand())
    )


def test_a_release_waits_for_the_quota_row_before_adding_gpu_hours(project):
    _limit(project, max_gpus=4)
    with SessionLocal() as db:
        reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=1))
        db.commit()
    _waits_for_the_quota_lock(project, lambda db: release_project_quota(db, job_id="j1", gpu_hours_consumed=1.0))


def test_gpu_hours_released_while_another_transaction_adds_some_are_not_lost(project):
    """The release reads the hours only once it holds the row, so neither addition is overwritten."""
    _limit(project, max_gpus=4)
    with SessionLocal() as db:
        reserve_project_quota(db, project_id=project, job_id="j1", demand=_demand(gpus=1))
        db.commit()

    with SessionLocal() as holder:
        quota = configured_quota(holder, project, lock=True)
        quota.used_gpu_hours = float(quota.used_gpu_hours) + 1.0  # not committed yet

        def release():
            with SessionLocal() as db:
                release_project_quota(db, job_id="j1", gpu_hours_consumed=2.0)
                db.commit()

        worker = threading.Thread(target=release)
        worker.start()
        worker.join(timeout=0.5)
        assert worker.is_alive()  # waiting for the row
        holder.commit()
        worker.join(timeout=10)

    with SessionLocal() as db:
        assert configured_quota(db, project).used_gpu_hours == 3.0


def test_changing_limits_waits_for_admissions_in_progress(project):
    _limit(project, max_gpus=4)
    _waits_for_the_quota_lock(project, lambda db: update_project_quota(db, project_id=project, max_gpus=2))
