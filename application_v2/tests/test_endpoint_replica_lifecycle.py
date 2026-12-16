"""Inference replica lifecycle: ready-only routing, graceful draining and SLO tracking."""

from __future__ import annotations

from datetime import datetime, timedelta
import pytest
from xgpu.endpoints.lifecycle import (
    EndpointSloTracker,
    InvalidLifecycleTransitionError,
    ReplicaLifecycleManager,
    ReplicaLifecycleState,
)


def test_ready_only_routing_draining_and_slos() -> None:
    mgr = ReplicaLifecycleManager(readiness_timeout_seconds=120)
    t0 = datetime(2026, 12, 10, 12, 0, 0)

    r1 = mgr.register_replica(replica_id="rep-1", endpoint_id="ep-llm", now=t0, drain_grace_seconds=60)
    r2 = mgr.register_replica(replica_id="rep-2", endpoint_id="ep-llm", now=t0, drain_grace_seconds=60)
    assert r1.state == ReplicaLifecycleState.STARTING
    assert r2.state == ReplicaLifecycleState.STARTING
    assert mgr.select_routable_replica("ep-llm") is None

    # LOADING must NEVER receive requests, and READY requires warmup_completed=True
    mgr.report_health_probe(replica_id="rep-1", state=ReplicaLifecycleState.LOADING, now=t0 + timedelta(seconds=5))
    assert mgr.select_routable_replica("ep-llm") is None
    with pytest.raises(ValueError, match="warmup_completed"):
        mgr.report_health_probe(replica_id="rep-1", state=ReplicaLifecycleState.READY, warmup_completed=False)

    # Warmup passes -> READY -> routable!
    mgr.report_health_probe(
        replica_id="rep-1",
        state=ReplicaLifecycleState.READY,
        warmup_completed=True,
        now=t0 + timedelta(seconds=20),
    )
    selected = mgr.select_routable_replica("ep-llm")
    assert selected is not None and selected.replica_id == "rep-1"

    # Active generation starts on rep-1; downscale puts rep-1 into DRAINING
    mgr.begin_request("rep-1")
    mgr.begin_drain(replica_id="rep-1", now=t0 + timedelta(seconds=30), grace_seconds=60)
    assert mgr.select_routable_replica("ep-llm") is None  # DRAINING stops accepting new requests
    # Cannot terminate while active generation is still within 60s grace window!
    assert mgr.get("rep-1").can_terminate(t0 + timedelta(seconds=60)) is False
    # Once generation finishes, replica can terminate immediately
    mgr.finish_request("rep-1")
    assert mgr.get("rep-1").can_terminate(t0 + timedelta(seconds=61)) is True

    # rep-2 stays stuck in STARTING past readiness_timeout_seconds -> FAILED with explicit error
    timed_out = mgr.enforce_readiness_timeouts(t0 + timedelta(seconds=125))
    assert [r.replica_id for r in timed_out] == ["rep-2"]
    assert mgr.get("rep-2").state == ReplicaLifecycleState.FAILED
    assert "readiness timeout" in (mgr.get("rep-2").readiness_error or "")

    # Illegal transition back from FAILED is blocked
    with pytest.raises(InvalidLifecycleTransitionError):
        mgr.report_health_probe(
            replica_id="rep-2", state=ReplicaLifecycleState.READY, warmup_completed=True
        )

    # SLO tracking records TTFT/p95/errors and scales up when p95 latency breaches target
    slo = EndpointSloTracker()
    for i in range(10):
        slo.record(endpoint_id="ep-llm", ttft_ms=120.0 + i * 10, total_latency_ms=2400.0, failed=(i == 0))
    snap = slo.snapshot("ep-llm")
    assert snap.sample_count == 10
    assert snap.error_count == 1
    assert snap.ttft_p95_ms >= 200.0
    recommended = slo.recommend_replicas(
        endpoint_id="ep-llm",
        current_ready=1,
        inflight_requests=4,
        min_replicas=1,
        max_replicas=5,
        target_p95_ms=1000.0,
    )
    assert recommended >= 2
