"""Result verification resolves at its deadline even when a checker never answers."""

from __future__ import annotations

from datetime import timedelta
from xgpu.clock import utcnow
from xgpu.db import SessionLocal
from xgpu.jobs.domain import TaskStatus, Verification
from xgpu.jobs.models import Job


def test_verification_deadline_resolves_missing_checker_as_inconclusive(api, monkeypatch) -> None:
    monkeypatch.setenv("XGPU_VERIFY_RATE", "1.0")
    monkeypatch.setenv("XGPU_VERIFY_DEADLINE_SECONDS", "60")
    from xgpu.config import get_settings

    get_settings.cache_clear()
    try:
        host_owner = api.user("ver_host")
        job_owner = api.user("ver_user")
        srv = api.server(host_owner, name="only-one-node", shared=True, tasks_limit=1)
        scene = api.blend_model(job_owner, name="ver-scene")
        job = api.render_job(job_owner, scene["id"], frame_start=1, frame_end=1)

        t0 = utcnow()
        api.schedule(now=t0)
        hb = api.heartbeat(srv)
        a_id = hb["assignments"][0]["attempt_id"]
        a_prefix = hb["assignments"][0]["outputs"]["prefix"]
        api.event(srv, a_id, status="RUNNING")
        api.storage.put(a_prefix + "frame_0001.png", b"rendered-frame")
        api.event(srv, a_id, status="SUCCEEDED")

        # Immediately after completion, task awaits verification on a second checker node
        with SessionLocal() as db:
            j = db.get(Job, job["id"])
            work_task = next(t for t in j.tasks if not t.is_check)
            assert work_task.verification == Verification.PENDING

        # After verify_deadline_seconds (60s) with NO checker node, reconciler resolves explicitly as INCONCLUSIVE!
        api.schedule(now=t0 + timedelta(seconds=120))
        with SessionLocal() as db:
            j = db.get(Job, job["id"])
            work_task = next(t for t in j.tasks if not t.is_check)
            check_tasks = [t for t in j.tasks if t.is_check]
            assert work_task.verification == Verification.INCONCLUSIVE
            assert len(check_tasks) == 1 and check_tasks[0].status == TaskStatus.CANCELLED
            assert j.status.value == "SUCCEEDED"
    finally:
        get_settings.cache_clear()
