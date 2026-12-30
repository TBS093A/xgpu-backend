"""Shared presentation, lookup, metrics, and polling helpers for inference endpoint routers."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.authz.guards import load_readable
from xgpu.authz.policy import ENDPOINTS, visible
from xgpu.compute.models import Server
from xgpu.endpoints import service
from xgpu.endpoints.api_schemas import (
    POLL_SECONDS,
    EndpointMetricsSchema,
    EndpointRevisionSchema,
    EndpointSchema,
    ReplicaNodeStatusSchema,
    ReplicaStatusSchema,
)
from xgpu.endpoints.lifecycle import summarize_endpoint_requests
from xgpu.endpoints.models import (
    REQUEST_OPEN,
    EndpointRequest,
    EndpointRevision,
    InferenceEndpoint,
    RequestStatus,
)
from xgpu.jobs.domain import ATTEMPT_ACTIVE
from xgpu.observability import (
    inference_request_duration_seconds,
    inference_tokens_per_second,
    inference_tokens_total,
    inference_ttft_seconds,
)

METRICS_WINDOW = 200


def _present_revision(endpoint: InferenceEndpoint, rev: EndpointRevision) -> EndpointRevisionSchema:
    return EndpointRevisionSchema(
        id=rev.id,
        endpoint_id=rev.endpoint_id,
        revision_number=rev.revision_number,
        runtime_id=rev.runtime_id,
        traffic_weight=rev.traffic_weight,
        state=rev.state,
        params=rev.params,
        replicas=[job.id for job in service.active_replicas(endpoint, revision_id=rev.id)],
        created_at=rev.created_at,
        activated_at=rev.activated_at,
    )


def _extract_stage_from_log(log_tail: str | None) -> str | None:
    if not log_tail:
        return None
    for raw in reversed(log_tail.splitlines()):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("XGPU_STAGE:"):
            return line[len("XGPU_STAGE:") :].strip()[:120]
        if line.startswith(("Pipeline stage ", "Pipeline gang handshake", "Loading model:", "Compute-first")):
            return line[:120]
        if line.startswith("xgpu-agent: python"):
            return "Python runtime ready — loading model"
    return None


def _latest_task_attempt(task) -> Any:
    attempts = list(getattr(task, "attempt_list", None) or ())
    if not attempts:
        return None
    active = [a for a in attempts if a.status in ATTEMPT_ACTIVE]
    pool = active or attempts
    return max(pool, key=lambda a: a.id)


def _node_loading_status(
    task,
    attempt,
    server_names: dict[int, str],
    *,
    head_ready: bool = False,
) -> ReplicaNodeStatusSchema:
    rank = int(getattr(task, "rank", 0) or 0)
    raw_status = (
        (attempt.status.value if hasattr(attempt.status, "value") else str(attempt.status))
        if attempt is not None
        else (task.status.value if hasattr(task.status, "value") else str(task.status))
    )
    stage_from_log = _extract_stage_from_log(attempt.log_tail) if attempt is not None else None
    raw_progress = float((attempt.progress if attempt is not None else None) or task.progress or 0.0)
    worker_ready = (
        rank > 0
        and attempt is not None
        and raw_status == "RUNNING"
        and (head_ready or raw_progress >= 1.0 or (stage_from_log is not None and stage_from_log.startswith("Ready")))
    )
    ready = bool(attempt is not None and (attempt.ready_at is not None or worker_ready))
    if ready:
        status, progress, stage = "READY", 1.0, "Ready"
    elif attempt is None:
        status = raw_status
        progress, stage = 0.0, "Waiting for GPU slot"
    else:
        status = raw_status
        progress = max(0.0, min(0.99, raw_progress))
        stage = stage_from_log or (
            "Assigned — starting agent" if status == "ASSIGNED" else "Downloading model / preparing runtime"
        )
    server_id = attempt.server_id if attempt is not None else None
    return ReplicaNodeStatusSchema(
        task_id=task.id,
        rank=rank,
        server_id=server_id,
        server_name=server_names.get(server_id) if server_id is not None else None,
        status=status,
        progress=round(progress, 4),
        ready=ready,
        stage=stage,
    )


def _present_replicas(db: Session, endpoint: InferenceEndpoint) -> tuple[list[ReplicaStatusSchema], bool, float]:
    active_jobs = service.active_replicas(endpoint)
    if not active_jobs:
        return [], False, 1.0

    server_ids: set[int] = set()
    latest_by_task: dict[int, Any] = {}
    for job in active_jobs:
        for task in job.tasks:
            att = _latest_task_attempt(task)
            latest_by_task[task.id] = att
            if att is not None and att.server_id is not None:
                server_ids.add(att.server_id)

    server_names = (
        dict(db.query(Server.id, Server.name).filter(Server.id.in_(server_ids)).all()) if server_ids else {}
    )
    statuses: list[ReplicaStatusSchema] = []
    for job in active_jobs:
        ordered_tasks = sorted(job.tasks, key=lambda t: (int(getattr(t, "rank", 0) or 0), t.id))
        head_att = latest_by_task.get(ordered_tasks[0].id) if ordered_tasks else None
        head_ready = bool(head_att is not None and head_att.ready_at is not None)
        nodes = [
            _node_loading_status(t, latest_by_task.get(t.id), server_names, head_ready=head_ready)
            for t in ordered_tasks
        ]
        ready = bool(nodes) and all(n.ready for n in nodes)
        progress = 1.0 if ready else (sum(n.progress for n in nodes) / len(nodes) if nodes else 0.0)
        rep_status = (
            "READY"
            if ready
            else ("LOADING" if any(n.status in ("RUNNING", "ASSIGNED", "READY") for n in nodes) else "PENDING")
        )
        statuses.append(
            ReplicaStatusSchema(
                job_id=job.id,
                revision_id=job.revision_id,
                status=rep_status,
                progress=round(progress, 4),
                ready=ready,
                nodes=nodes,
            )
        )
    is_loading = any(not r.ready for r in statuses)
    overall = sum(r.progress for r in statuses) / len(statuses)
    return statuses, is_loading, round(overall, 4)


def _present_metrics(db: Session, endpoint: InferenceEndpoint) -> EndpointMetricsSchema:
    recent = (
        db.query(EndpointRequest)
        .filter(
            EndpointRequest.endpoint_id == endpoint.id,
            EndpointRequest.status.in_([RequestStatus.DONE, RequestStatus.FAILED]),
        )
        .order_by(EndpointRequest.created_at.desc())
        .limit(METRICS_WINDOW)
        .all()
    )
    return EndpointMetricsSchema(**summarize_endpoint_requests(recent))


def _extract_usage_and_timings(
    output: Any,
    *,
    elapsed_s: float,
    ttft_s: float | None = None,
) -> tuple[dict[str, int] | None, dict[str, Any]]:
    usage: dict[str, int] | None = None
    timings: dict[str, Any] = {"total_ms": round(max(0.0, elapsed_s * 1000.0), 2)}
    if isinstance(output, dict):
        raw_usage = output.get("usage")
        if isinstance(raw_usage, dict):
            p_tok = max(0, int(raw_usage.get("prompt_tokens") or 0))
            c_tok = max(0, int(raw_usage.get("completion_tokens") or 0))
            usage = {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": max(p_tok + c_tok, int(raw_usage.get("total_tokens") or 0)),
            }
        raw_timings = output.get("timings")
        if isinstance(raw_timings, dict):
            timings.update({k: v for k, v in raw_timings.items() if v is not None})
    if ttft_s is not None and timings.get("ttft_ms") is None:
        timings["ttft_ms"] = round(max(0.0, ttft_s * 1000.0), 2)
    return usage, timings


def _observe_inference_metrics(output: Any, *, elapsed_s: float, observe_ttft: bool = True) -> None:
    inference_request_duration_seconds.observe(max(0.0, elapsed_s))
    usage, timings = _extract_usage_and_timings(output, elapsed_s=elapsed_s)
    if usage:
        if usage["prompt_tokens"] > 0:
            inference_tokens_total.labels(kind="prompt").inc(usage["prompt_tokens"])
        if usage["completion_tokens"] > 0:
            inference_tokens_total.labels(kind="completion").inc(usage["completion_tokens"])
    tok_s = timings.get("tokens_per_second")
    if isinstance(tok_s, (int, float)) and tok_s > 0:
        inference_tokens_per_second.observe(float(tok_s))
    if observe_ttft:
        ttft_ms = timings.get("ttft_ms")
        if isinstance(ttft_ms, (int, float)) and ttft_ms >= 0:
            inference_ttft_seconds.observe(float(ttft_ms) / 1000.0)


def _present(db: Session, endpoint: InferenceEndpoint) -> EndpointSchema:
    open_requests = (
        db.query(EndpointRequest)
        .filter(
            EndpointRequest.endpoint_id == endpoint.id,
            EndpointRequest.status.in_(list(REQUEST_OPEN)),
        )
        .count()
    )
    replica_statuses, is_loading, loading_progress = _present_replicas(db, endpoint)
    return EndpointSchema(
        id=endpoint.id,
        user_id=endpoint.user_id,
        project_id=endpoint.project_id,
        name=endpoint.name,
        params=endpoint.params,
        min_replicas=endpoint.min_replicas,
        max_replicas=endpoint.max_replicas,
        target_backlog=endpoint.target_backlog,
        idle_seconds=endpoint.idle_seconds,
        created_at=endpoint.created_at,
        last_request_at=endpoint.last_request_at,
        replicas=[r.job_id for r in replica_statuses],
        replica_statuses=replica_statuses,
        is_loading=is_loading,
        loading_progress=loading_progress,
        open_requests=open_requests,
        metrics=_present_metrics(db, endpoint),
        revisions=[_present_revision(endpoint, r) for r in endpoint.revisions],
    )


def _assert_endpoint_key_scope(actor: Principal, endpoint_id: str) -> None:
    if actor.endpoint_id is not None and actor.endpoint_id != endpoint_id:
        raise HTTPException(
            status_code=403,
            detail=f"API key is strictly scoped to endpoint {actor.endpoint_id!r}, not {endpoint_id!r}",
        )


def _resolve_endpoint_by_model(db: Session, actor: Principal, model: str) -> InferenceEndpoint:
    if actor.endpoint_id is not None:
        bound = db.get(InferenceEndpoint, actor.endpoint_id)
        if bound is None:
            raise HTTPException(status_code=404, detail="Bound inference endpoint not found")
        if model in {bound.id, bound.name, "default"}:
            return bound
        raise HTTPException(
            status_code=403,
            detail=f"API key is strictly scoped to endpoint {bound.name!r} ({bound.id})",
        )
    by_id = db.get(InferenceEndpoint, model)
    if by_id is not None:
        return load_readable(db, actor, ENDPOINTS, by_id.id)
    found = (
        visible(db, actor, ENDPOINTS)
        .filter(InferenceEndpoint.name == model)
        .order_by(InferenceEndpoint.created_at.desc())
        .first()
    )
    if found is None:
        raise HTTPException(status_code=404, detail=f"Inference endpoint {model!r} not found")
    return found


def _wait_for(db: Session, request_id: str, seconds: float) -> EndpointRequest:
    deadline = time.monotonic() + seconds
    while True:
        db.expire_all()
        request = db.get(EndpointRequest, request_id)
        if request.status not in REQUEST_OPEN or time.monotonic() >= deadline:
            return request
        db.rollback()  # no transaction held while waiting
        time.sleep(POLL_SECONDS)


async def _await_request_async(db: Session, request_id: str, max_wait: float) -> EndpointRequest:
    deadline = time.monotonic() + max_wait
    while True:
        db.expire_all()
        done_req = db.get(EndpointRequest, request_id)
        if done_req.status not in REQUEST_OPEN or time.monotonic() >= deadline:
            return done_req
        db.rollback()
        await asyncio.sleep(POLL_SECONDS)
