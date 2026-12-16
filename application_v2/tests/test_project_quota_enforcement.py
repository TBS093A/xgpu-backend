"""Project resource quotas are enforced: at submit (jobs, GPU-hours, a gang that can never fit) and
by the scheduler (GPUs, CPU and RAM the project holds at once). A project without a configured
quota has no limits."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from xgpu import config
from xgpu.clock import utcnow
from xgpu.db import unit_of_work
from xgpu.jobs.models import Attempt
from xgpu.quotas_policy import ProjectResourceQuota


@pytest.fixture(autouse=True)
def allowed_images(monkeypatch):
    settings = replace(config.get_settings(), container_images=("python:3.12-slim",))
    monkeypatch.setattr("xgpu.workloads.container_batch.get_settings", lambda: settings)


@pytest.fixture
def alice(api):
    return api.user("quota_alice")


@pytest.fixture
def project(api, alice):
    org = api.organization(alice, "quota-org")
    resp = api.client.post(
        f"/organizations/{org['id']}/projects", json={"name": "Training", "slug": "training"}, headers=alice
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _limit(api, headers, project_id, **limits):
    resp = api.client.put(f"/projects/{project_id}/quotas", json=limits, headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _quotas(api, headers, project_id):
    resp = api.client.get(f"/projects/{project_id}/quotas", headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _submit(api, headers, project_id, *, tasks=1, gpu_count=1):
    params = {"image": "python:3.12-slim", "command": ["python", "-V"], "tasks": tasks, "gpu_count": gpu_count}
    return api.client.post(
        "/jobs", json={"workload_type": "container-batch", "project_id": project_id, "params": params}, headers=headers
    )


def _start(api, node, assignment):
    assert api.event(node, assignment["attempt_id"], status="RUNNING")["accepted"]


def _finish(api, node, assignment):
    api.event(node, assignment["attempt_id"], status="SUCCEEDED")


# --- no configured quota ------------------------------------------------------------------------


def test_a_project_without_a_configured_quota_has_no_limits(api, alice, project):
    for _ in range(3):
        resp = _submit(api, alice, project, tasks=2, gpu_count=16)
        assert resp.status_code == 201, resp.text

    summary = _quotas(api, alice, project)

    assert summary["limit"] == {"gpus": None, "cpu_cores": None, "ram_mb": None, "concurrent_jobs": None, "gpu_hours": None}
    assert summary["available"] == {
        "gpus": None,
        "cpu_cores": None,
        "ram_mb": None,
        "concurrent_jobs": None,
        "gpu_hours": None,
    }
    with unit_of_work() as db:
        assert db.get(ProjectResourceQuota, project) is None  # submitting does not create one


# --- at submit ----------------------------------------------------------------------------------


def test_concurrent_jobs_are_limited_and_a_finished_job_frees_its_slot(api, alice, project):
    _limit(api, alice, project, max_concurrent_jobs=1)
    first = _submit(api, alice, project)
    assert first.status_code == 201, first.text

    second = _submit(api, alice, project)

    assert second.status_code == 429, second.text
    assert "concurrent jobs quota exceeded" in second.json()["detail"]
    assert api.client.post(f"/jobs/{first.json()['id']}/cancel", headers=alice).status_code == 200
    assert _submit(api, alice, project).status_code == 201


def test_a_task_that_needs_more_gpus_than_the_project_may_hold_is_refused(api, alice, project):
    _limit(api, alice, project, max_gpus=2)

    too_big = _submit(api, alice, project, gpu_count=3)

    assert too_big.status_code == 429, too_big.text
    assert "GPU quota exceeded" in too_big.json()["detail"]
    # Many tasks that fit one at a time are accepted: the scheduler spreads them out.
    assert _submit(api, alice, project, tasks=5, gpu_count=2).status_code == 201


def test_gpu_jobs_are_refused_once_the_gpu_hours_are_used_up(api, alice, project):
    _limit(api, alice, project, max_gpu_hours=0.0)

    gpu_job = _submit(api, alice, project)

    assert gpu_job.status_code == 429, gpu_job.text
    assert "GPU-hours quota exceeded" in gpu_job.json()["detail"]
    assert _submit(api, alice, project, gpu_count=0).status_code == 201  # CPU-only work uses no GPU-hours


# --- in the scheduler ---------------------------------------------------------------------------


def test_the_scheduler_places_no_more_gpus_than_the_project_may_hold(api, alice, project):
    _limit(api, alice, project, max_gpus=1)
    node = api.server(alice, capabilities=("container-batch",), tasks_limit=3, gpu_count=3)
    job = _submit(api, alice, project, tasks=3).json()

    assert api.schedule().assigned == 1
    detail = api.job(alice, job["id"])
    assert detail["pending_reason"] == "QUOTA"

    first = api.heartbeat(node)["assignments"]
    assert len(first) == 1
    _start(api, node, first[0])
    summary = _quotas(api, alice, project)
    assert summary["used"]["gpus"] == 1 and summary["available"]["gpus"] == 0
    assert summary["used"]["concurrent_jobs"] == 1 and summary["reserved"]["concurrent_jobs"] == 0

    _finish(api, node, first[0])
    assert api.schedule().assigned == 1  # the GPU it held is the project's again


def test_the_placement_explanation_gives_the_same_quota_reason(api, alice, project):
    _limit(api, alice, project, max_gpus=1)
    api.server(alice, capabilities=("container-batch",), tasks_limit=2, gpu_count=2)
    job = _submit(api, alice, project, tasks=2).json()
    api.schedule()

    explained = api.client.get(f"/jobs/{job['id']}/placement", headers=alice)

    assert explained.status_code == 200, explained.text
    pending = [g for g in explained.json()["groups"] if g["status"] == "PENDING"]
    assert len(pending) == 1
    assert pending[0]["pending_reason"] == "QUOTA"
    assert pending[0]["live_decision"]["pending_reason"] == "QUOTA"
    assert "holds 1/1 GPUs" in pending[0]["live_decision"]["detail"]


def test_cpu_and_ram_the_project_holds_are_limited_too(api, alice, project):
    _limit(api, alice, project, max_cpu_cores=1.0)
    api.server(alice, capabilities=("container-batch",), tasks_limit=2, gpu_memory_mb=0, cpu_cores=8)
    params = {"image": "python:3.12-slim", "command": ["python", "-V"], "tasks": 2, "gpu": False, "cpu_cores": 1.0}
    resp = api.client.post(
        "/jobs", json={"workload_type": "container-batch", "project_id": project, "params": params}, headers=alice
    )
    assert resp.status_code == 201, resp.text

    assert api.schedule().assigned == 1


def test_another_projects_usage_does_not_count(api, alice, project):
    _limit(api, alice, project, max_gpus=1)
    other_org = api.organization(alice, "other-org")
    other = api.client.post(
        f"/organizations/{other_org['id']}/projects", json={"name": "Other", "slug": "other"}, headers=alice
    ).json()["id"]
    api.server(alice, capabilities=("container-batch",), tasks_limit=4, gpu_count=4)
    _submit(api, alice, other, tasks=2)

    assert api.schedule().assigned == 2
    _submit(api, alice, project, tasks=2)
    assert api.schedule().assigned == 1


# --- finishing ----------------------------------------------------------------------------------


def test_a_finished_job_adds_the_gpu_hours_it_used(api, alice, project):
    _limit(api, alice, project, max_gpu_hours=100.0)
    node = api.server(alice, capabilities=("container-batch",), tasks_limit=1, gpu_count=1)
    job = _submit(api, alice, project).json()
    api.schedule()
    assignment = api.heartbeat(node)["assignments"][0]
    _start(api, node, assignment)
    with unit_of_work() as db:  # it has been running for half an hour on one GPU
        db.get(Attempt, assignment["attempt_id"]).started_at = utcnow() - timedelta(minutes=30)

    _finish(api, node, assignment)

    assert api.job(alice, job["id"])["status"] == "SUCCEEDED"
    summary = _quotas(api, alice, project)
    assert summary["used"]["gpu_hours"] == pytest.approx(0.5, abs=0.01)
    assert summary["used"]["concurrent_jobs"] == 0 and summary["reserved"]["concurrent_jobs"] == 0
    assert summary["used"]["gpus"] == 0
