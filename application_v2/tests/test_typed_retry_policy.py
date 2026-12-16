"""Typed retries: user errors fail fast, transient errors back off, OOM moves to more VRAM."""

from __future__ import annotations

from datetime import datetime, timedelta
from xgpu.clock import utcnow
from xgpu.config import get_settings
import pytest
from xgpu.jobs.retry_policy import (
    FailureReason,
    JobControlState,
    JobTimeBudget,
    evaluate_retry,
)


def test_user_error_backoff_and_oom_vram_escalation(api, client, monkeypatch):
    """USER_ERROR fails immediately; transient NCCL honors retry_after_at; OOM moves to a larger-VRAM GPU."""
    alice = api.user("retry_policy_alice")
    model = api.blend_model(alice)
    small_gpu = api.server(alice, name="gpu-8gb", gpu_memory_mb=8_000)
    big_gpu = api.server(alice, name="gpu-24gb", gpu_memory_mb=24_000)

    # A) USER_ERROR fails immediately with 0 retries
    j_user = api.render_job(alice, model["id"], frame_start=1, frame_end=1, frames_per_task=1)
    api.schedule()
    assigned_node = None
    a_user = None
    for srv in (small_gpu, big_gpu):
        hb = api.heartbeat(srv)["assignments"]
        if hb:
            assigned_node = srv
            a_user = hb[0]
            break
    assert a_user is not None
    api.event(assigned_node, a_user["attempt_id"], status="FAILED", error="SyntaxError: invalid syntax in script")
    j_user_after = api.job(alice, j_user["id"])
    assert j_user_after["status"] == "FAILED"
    assert j_user_after["tasks"][0]["attempts"] == 1  # ZERO retries!

    # B) Transient NCCL failure honors exponential backoff (`retry_after_at`)
    monkeypatch.setenv("XGPU_RETRY_BACKOFF_BASE_SECONDS", "10")
    get_settings.cache_clear()
    try:
        j_nccl = api.render_job(alice, model["id"], frame_start=1, frame_end=1, frames_per_task=1)
        now = utcnow()
        api.schedule(now)
        srv_used = None
        a_nccl = None
        for srv in (small_gpu, big_gpu):
            hb = api.heartbeat(srv)["assignments"]
            if hb:
                srv_used = srv
                a_nccl = hb[0]
                break
        assert a_nccl is not None
        api.event(srv_used, a_nccl["attempt_id"], status="FAILED", error="NCCL timeout in allreduce")
        # Immediately after failure, scheduler MUST NOT assign because retry_after_at is ~10s in the future
        assert api.schedule(utcnow() + timedelta(seconds=1)).assigned == 0
        # After backoff window elapses (still inside 30s heartbeat timeout), scheduler assigns retry!
        assert api.schedule(utcnow() + timedelta(seconds=15)).assigned == 1
        # Clean up j_nccl so both GPUs are free for test C
        assert client.post(f"/jobs/{j_nccl['id']}/cancel", headers=alice).status_code == 200
    finally:
        monkeypatch.setenv("XGPU_RETRY_BACKOFF_BASE_SECONDS", "0")
        get_settings.cache_clear()

    # C) OOM on 8GB GPU escalates min_gpu_memory_mb_override to 12GB -> retry lands strictly on 24GB GPU!
    # Pin initial placement by taking big_gpu offline temporarily or using a busy slot, then bring big_gpu online
    j_oom = api.render_job(alice, model["id"], frame_start=1, frame_end=1, frames_per_task=1)
    # Occupy big_gpu with another job so j_oom initially lands on small_gpu (8GB)
    blocker = api.render_job(alice, model["id"], frame_start=1, frame_end=1, frames_per_task=1)
    api.schedule()
    a_small = api.heartbeat(small_gpu)["assignments"][0]
    a_big = api.heartbeat(big_gpu)["assignments"][0]
    # Free big_gpu (cancel whichever job landed on big_gpu) and OOM the job on small_gpu
    oom_job_id = a_small["job_id"]
    other_job_id = a_big["job_id"]
    assert client.post(f"/jobs/{other_job_id}/cancel", headers=alice).status_code == 200

    api.event(small_gpu, a_small["attempt_id"], status="FAILED", error="CUDA out of memory")
    assert api.schedule().assigned == 1
    # Retry MUST land on big_gpu (24GB), NOT small_gpu (8GB)!
    assert api.heartbeat(small_gpu)["assignments"] == []
    big_retry = api.heartbeat(big_gpu)["assignments"]
    assert len(big_retry) == 1
    assert big_retry[0]["job_id"] == oom_job_id
    # Ensure unused variable lint clean
    assert {j_oom["id"], blocker["id"]} == {oom_job_id, other_job_id}


def test_typed_retries_oom_fallback_and_restart_safe_deadlines() -> None:
    # Validation/user errors NEVER retried; preemption never consumes budget; OOM suggests VRAM fallback
    assert evaluate_retry(reason=FailureReason.VALIDATION_ERROR, prior_reason_failures=0).should_retry is False
    assert evaluate_retry(reason=FailureReason.USER_ERROR, prior_reason_failures=0).should_retry is False
    preempt = evaluate_retry(reason=FailureReason.PREEMPTION, prior_reason_failures=50)
    assert preempt.should_retry is True and preempt.consumes_budget is False
    oom = evaluate_retry(reason=FailureReason.OOM, prior_reason_failures=0, current_vram_mb=24000)
    assert oom.should_retry is True and oom.fallback_min_vram_mb == 36000
    assert evaluate_retry(reason=FailureReason.OOM, prior_reason_failures=1, current_vram_mb=24000).should_retry is False

    # T06: Deadline survives serialization/restart, pause/resume tracks accumulated run time
    t0 = datetime(2026, 12, 10, 10, 0, 0)
    budget = JobTimeBudget(
        job_id="train-42",
        created_at=t0,
        state=JobControlState.RUNNING,
        started_at=t0,
        gang_ready_at=t0 + timedelta(seconds=10),
        max_run_duration_seconds=120,
        deadline_at=t0 + timedelta(minutes=10),
    )
    budget.pause(now=t0 + timedelta(seconds=50), checkpoint_id="ckpt-50")
    assert budget.state == JobControlState.PAUSED
    # Simulate control-plane restart via snapshot roundtrip
    restored = JobTimeBudget.from_dict(budget.to_dict())
    assert restored.accumulated_run_seconds == pytest.approx(50.0)
    restored.resume(now=t0 + timedelta(seconds=60))
    assert restored.state == JobControlState.PENDING
    restored.state = JobControlState.RUNNING
    restored.started_at = t0 + timedelta(seconds=65)
    # 50s prior + 75s new = 125s >= 120s max_run_duration -> TIMED_OUT
    assert restored.evaluate_timeouts(t0 + timedelta(seconds=140)) == "max_run_duration_exceeded"
    assert restored.state == JobControlState.TIMED_OUT
