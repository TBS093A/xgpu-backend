"""Inference endpoints: create, invoke, OpenAI-compatible SSE streaming, canary rollouts & agent relay.

- ``POST /endpoints/{id}/invoke`` queues the request (routed via canary weights) and waits up to
  ``wait_seconds`` for the answer (200 when ready, else 202).
- ``POST /v1/chat/completions`` supports OpenAI-compatible non-streaming JSON and live token-by-token
  SSE streaming (``stream=True`` -> ``text/event-stream`` with cancel-on-disconnect).
- ``POST /v1/embeddings`` returns OpenAI-compatible embedding responses.
- ``POST /endpoints/{id}/revisions``, ``PUT /endpoints/{id}/traffic``, ``POST /endpoints/{id}/rollback``
  manage warmup-gated canary deployments and instant rollback.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy.orm import Session

from xgpu.auth.deps import get_current_server, principal_user, require_principal
from xgpu.auth.principal import Principal
from xgpu.authz.guards import load_editable, load_readable
from xgpu.authz.policy import AI_MODELS, ENDPOINTS, visible
from xgpu.catalog.models import AiModel
from xgpu.clock import utcnow
from xgpu.compute.models import Server
from xgpu.config import get_settings
from xgpu.db import SessionLocal, get_db
from xgpu.endpoints import keys as endpoint_keys
from xgpu.endpoints import service
from xgpu.endpoints.benchmark import BenchmarkConfig, create_benchmark_run, execute_endpoint_benchmark
from xgpu.endpoints.lifecycle import summarize_endpoint_requests
from xgpu.endpoints.models import (
    REQUEST_OPEN,
    EndpointApiKey,
    EndpointRequest,
    EndpointRevision,
    InferenceEndpoint,
    RequestStatus,
)
from xgpu.endpoints.optimizer import build_optimization_plan
from xgpu.endpoints.runtimes import format_embeddings_response
from xgpu.jobs import service as jobs
from xgpu.jobs.domain import ATTEMPT_ACTIVE, JOB_TERMINAL, JobStatus
from xgpu.jobs.models import Job
from xgpu.observability import (
    inference_request_duration_seconds,
    inference_tokens_per_second,
    inference_tokens_total,
    inference_ttft_seconds,
)
from xgpu.web.pagination import Page, PageParams, paginate
from xgpu.storage.base import Storage
from xgpu.storage.deps import get_storage
from xgpu.tenancy.service import resolve_target_project
from xgpu.workloads.base import WorkloadError

router = APIRouter(tags=["endpoints"])
agent_router = APIRouter(prefix="/agent/v1", tags=["agent"])

MAX_BODY_BYTES = 4 * 1024 * 1024  # a request or an answer (base64 images fit)
POLL_SECONDS = 0.05
MAX_CLAIM_WAIT = 25  # below the agent's HTTP timeout

# Humans have every scope; PATs and project service accounts need these (machine clients of the
# OpenAI-compatible API use inference:invoke). Tenant isolation comes from authz.policy.
_invoker = require_principal("inference:invoke")
_manager = require_principal("endpoints:manage")


def _small(value: Any, what: str) -> Any:
    if len(json.dumps(value)) > MAX_BODY_BYTES:
        raise ValueError(f"{what} is larger than {MAX_BODY_BYTES // 2**20} MiB")
    return value


class EndpointCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    project_id: int | None = Field(
        default=None, description="Owning project (defaults to the service account's project); members share it"
    )
    params: dict[str, Any] = Field(
        description="inference-server params: ai_model_id, task, device, runtime, tensor_parallel_size"
    )
    min_replicas: int = Field(
        default=0, ge=0, le=10, description="0: scale to zero when idle"
    )
    max_replicas: int = Field(default=1, ge=1, le=10)
    target_backlog: int = Field(
        default=8,
        ge=1,
        le=1_000,
        description="Open requests per replica before scaling up",
    )
    idle_seconds: int = Field(
        default=600,
        ge=30,
        le=7 * 24 * 3600,
        description="Scale down after this long idle",
    )

    @model_validator(mode="after")
    def _replicas(self):
        if self.min_replicas > self.max_replicas:
            raise ValueError("min_replicas must be <= max_replicas")
        return self


class EndpointRevisionSchema(BaseModel):
    id: str
    endpoint_id: str
    revision_number: int
    runtime_id: str
    traffic_weight: int
    state: str
    params: dict[str, Any]
    replicas: list[str]
    created_at: datetime
    activated_at: datetime | None


class EndpointRevisionCreateSchema(BaseModel):
    params: dict[str, Any] = Field(
        description="Overrides or full inference-server params (e.g. new ai_model_id or runtime='vllm')"
    )


class TrafficWeightsSchema(BaseModel):
    weights: dict[str, int] = Field(description="Map of revision_id -> weight (0..100), summing to 100")


class RollbackSchema(BaseModel):
    target_revision_id: str


class EndpointApiKeyCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    rpm_limit: int | None = Field(default=None, ge=1, le=100_000)
    ttl_seconds: int | None = Field(default=None, ge=60, le=31_536_000)


class EndpointApiKeySchema(BaseModel):
    id: str
    endpoint_id: str
    name: str
    key_prefix: str
    scopes: list[str]
    rpm_limit: int | None = None
    request_count: int = 0
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class EndpointApiKeyCreatedSchema(EndpointApiKeySchema):
    api_key: str  # raw xgpu_ep_... secret, returned once at creation/rotation


class OpenAiModelSchema(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "xgpu"
    xgpu_endpoint_id: str
    runtime: str
    task: str
    ready: bool
    replicas: int


class OpenAiModelListSchema(BaseModel):
    object: str = "list"
    data: list[OpenAiModelSchema]


class ReplicaNodeStatusSchema(BaseModel):
    task_id: int
    rank: int
    server_id: int | None = None
    server_name: str | None = None
    status: str
    progress: float = 0.0
    ready: bool = False
    stage: str | None = None


class ReplicaStatusSchema(BaseModel):
    job_id: str
    revision_id: str | None = None
    status: str
    progress: float = 0.0
    ready: bool = False
    nodes: list[ReplicaNodeStatusSchema] = Field(default_factory=list)


class EndpointMetricsSchema(BaseModel):
    sample_count: int = 0
    done_count: int = 0
    error_count: int = 0
    error_rate: float = 0.0
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    avg_tokens_per_second: float | None = None
    peak_tokens_per_second: float | None = None
    avg_decode_tokens_per_second: float | None = None
    avg_inter_token_latency_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    peak_vram_mb: int | None = None


class EndpointSchema(BaseModel):
    id: str
    user_id: int
    project_id: int | None = None
    name: str
    params: dict
    min_replicas: int
    max_replicas: int
    target_backlog: int
    idle_seconds: int
    created_at: datetime
    last_request_at: datetime | None
    replicas: list[str]  # ids of the active replica jobs
    replica_statuses: list[ReplicaStatusSchema] = Field(default_factory=list)
    is_loading: bool = False
    loading_progress: float = 1.0
    open_requests: int
    metrics: EndpointMetricsSchema = Field(default_factory=EndpointMetricsSchema)
    revisions: list[EndpointRevisionSchema] = Field(default_factory=list)


class InvokeSchema(BaseModel):
    input: dict[str, Any] = Field(
        description="e.g. {'prompt': ...}, {'text': ...} or {'image_base64': ...}"
    )
    wait_seconds: float = Field(default=60, ge=0, le=180)
    routing_key: str | None = Field(default=None, max_length=128)

    @field_validator("input")
    @classmethod
    def _input_size(cls, value: dict) -> dict:
        return _small(value, "input")


class RequestSchema(BaseModel):
    id: str
    status: str
    revision_id: str | None = None
    output: Any = None
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None

    @classmethod
    def of(cls, request: EndpointRequest) -> RequestSchema:
        return cls(
            id=request.id,
            status=request.status.value,
            revision_id=request.revision_id,
            output=request.output,
            error=request.error,
            created_at=request.created_at,
            finished_at=request.finished_at,
        )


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
    # In multi-node gang replicas (PP/TP), only rank 0 runs the relay and sets attempt.ready_at.
    # Worker ranks (rank > 0) signal readiness via XGPU_STAGE:Ready / XGPU_PROGRESS:100.0 (or once
    # rank 0 has completed the gang handshake and become READY).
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


METRICS_WINDOW = 200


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


@router.post("/endpoints", response_model=EndpointSchema, status_code=201)
def create_endpoint(
    data: EndpointCreateSchema,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    project_id = resolve_target_project(db, actor, data.project_id)
    scaling = data.model_dump(exclude={"name", "params", "project_id"})
    try:
        endpoint = service.create_endpoint(
            db, storage, principal_user(actor), data.name, data.params, project_id=project_id, **scaling
        )
    except WorkloadError as exc:
        db.rollback()
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    db.commit()
    return _present(db, endpoint)


@router.get("/endpoints", response_model=Page[EndpointSchema])
def list_endpoints(
    params: PageParams = Depends(),
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    query = visible(db, actor, ENDPOINTS)
    if actor.endpoint_id is not None:
        query = query.filter(InferenceEndpoint.id == actor.endpoint_id)
    return paginate(
        query, params, InferenceEndpoint.created_at.desc(), lambda e: _present(db, e)
    )


@router.get("/endpoints/{endpoint_id}", response_model=EndpointSchema)
def get_endpoint(
    endpoint_id: str,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    _assert_endpoint_key_scope(actor, endpoint_id)
    return _present(db, load_readable(db, actor, ENDPOINTS, endpoint_id))


@router.delete("/endpoints/{endpoint_id}", status_code=204)
def delete_endpoint(
    endpoint_id: str,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
):
    """Stops the replicas; open requests go with the endpoint."""
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id, for_update=True)
    service.delete_endpoint(db, endpoint, utcnow())
    db.commit()
    return Response(status_code=204)


# --- Canary revisions, traffic shifting & rollback (Review #5 / I03) -----------------------------


@router.get("/endpoints/{endpoint_id}/revisions", response_model=list[EndpointRevisionSchema])
def list_revisions(
    endpoint_id: str,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    endpoint = load_readable(db, actor, ENDPOINTS, endpoint_id)
    return [_present_revision(endpoint, r) for r in endpoint.revisions]


@router.post("/endpoints/{endpoint_id}/revisions", response_model=EndpointRevisionSchema, status_code=201)
def create_revision(
    endpoint_id: str,
    data: EndpointRevisionCreateSchema,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id, for_update=True)
    try:
        rev = service.create_revision(db, storage, principal_user(actor), endpoint, data.params)
    except WorkloadError as exc:
        db.rollback()
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    db.commit()
    return _present_revision(endpoint, rev)


@router.post("/endpoints/{endpoint_id}/revisions/{revision_id}/ready", response_model=EndpointRevisionSchema)
def mark_revision_ready(
    endpoint_id: str,
    revision_id: str,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
):
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id, for_update=True)
    try:
        rev = service.mark_revision_ready(db, endpoint, revision_id, utcnow())
    except WorkloadError as exc:
        db.rollback()
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    db.commit()
    return _present_revision(endpoint, rev)


@router.put("/endpoints/{endpoint_id}/traffic", response_model=list[EndpointRevisionSchema])
def set_traffic_weights(
    endpoint_id: str,
    data: TrafficWeightsSchema,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
):
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id, for_update=True)
    try:
        revs = service.set_traffic_weights(db, endpoint, data.weights)
    except WorkloadError as exc:
        db.rollback()
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    db.commit()
    return [_present_revision(endpoint, r) for r in revs]


@router.post("/endpoints/{endpoint_id}/rollback", response_model=EndpointRevisionSchema)
def rollback_endpoint(
    endpoint_id: str,
    data: RollbackSchema,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
):
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id, for_update=True)
    try:
        rev = service.rollback_endpoint(db, endpoint, data.target_revision_id, utcnow())
    except WorkloadError as exc:
        db.rollback()
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    db.commit()
    return _present_revision(endpoint, rev)


# --- Synchronous invoke & polling ----------------------------------------------------------------


def _wait_for(db: Session, request_id: str, seconds: float) -> EndpointRequest:
    deadline = time.monotonic() + seconds
    while True:
        db.expire_all()
        request = db.get(EndpointRequest, request_id)
        if request.status not in REQUEST_OPEN or time.monotonic() >= deadline:
            return request
        db.rollback()  # no transaction held while waiting
        time.sleep(POLL_SECONDS)


@router.post("/endpoints/{endpoint_id}/invoke", response_model=RequestSchema)
def invoke(
    endpoint_id: str,
    data: InvokeSchema,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    _assert_endpoint_key_scope(actor, endpoint_id)
    started_at = time.perf_counter()
    endpoint = load_readable(db, actor, ENDPOINTS, endpoint_id)
    request = service.submit_request(
        db, endpoint, data.input, utcnow(), routing_key=data.routing_key
    )
    db.commit()
    if request.revision_id:
        response.headers["X-XGPU-Revision-Id"] = request.revision_id
    request = _wait_for(
        db, request.id, min(data.wait_seconds, get_settings().endpoint_max_wait_seconds)
    )
    if request.status == RequestStatus.DONE:
        _observe_inference_metrics(request.output, elapsed_s=max(0.0, time.perf_counter() - started_at))
    elif request.status in REQUEST_OPEN:
        response.status_code = 202
    return RequestSchema.of(request)


class EndpointBenchmarkIn(BaseModel):
    total_requests: int = Field(default=8, ge=1, le=100)
    concurrency: int = Field(default=2, ge=1, le=16)
    prompt: str = Field(
        default="Explain how GPU tensor parallelism splits matrix multiplications across devices in 3 concise bullet points.",
        min_length=1,
        max_length=4000,
    )
    max_tokens: int = Field(default=96, ge=8, le=2048)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    stream: bool = False
    timeout_seconds: float = Field(default=180.0, ge=10.0, le=600.0)
    experiment_id: str | None = None
    run_name: str | None = Field(default=None, max_length=128)
    save_to_experiment: bool = True
    wait: bool = False


_active_benchmark_tasks: set[asyncio.Task[Any]] = set()


@router.post("/endpoints/{endpoint_id}/benchmark")
async def benchmark_endpoint(
    endpoint_id: str,
    data: EndpointBenchmarkIn,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """Run a bounded-concurrency inference stress test / throughput benchmark and save results to Experiments."""
    from xgpu.experiments.models import Experiment
    from xgpu.tenancy.service import require_project_access

    endpoint = load_readable(db, actor, ENDPOINTS, endpoint_id)
    if data.save_to_experiment:
        if data.experiment_id:
            exp = db.get(Experiment, data.experiment_id)
            if exp is None:
                raise HTTPException(status_code=404, detail="Experiment not found")
            require_project_access(db, actor, exp.project_id, write=True)
        elif endpoint.project_id is not None:
            require_project_access(db, actor, endpoint.project_id, write=True)

    cfg = BenchmarkConfig(
        total_requests=data.total_requests,
        concurrency=data.concurrency,
        prompt=data.prompt,
        max_tokens=data.max_tokens,
        temperature=data.temperature,
        stream=data.stream,
        timeout_seconds=data.timeout_seconds,
        experiment_id=data.experiment_id,
        run_name=data.run_name,
        save_to_experiment=data.save_to_experiment,
    )
    exp_id, run_id = create_benchmark_run(db, endpoint=endpoint, user_id=actor.user_id, config=cfg)
    db.commit()

    if data.wait:
        result = await execute_endpoint_benchmark(endpoint_id=endpoint.id, config=cfg, run_id=run_id)
        return {
            "status": "SUCCEEDED" if result["summary"]["succeeded"] > 0 else "FAILED",
            "endpoint_id": endpoint.id,
            "endpoint_name": endpoint.name,
            "experiment_id": exp_id,
            "run_id": run_id,
            "summary": result["summary"],
            "requests": result["requests"],
        }

    task = asyncio.create_task(execute_endpoint_benchmark(endpoint_id=endpoint.id, config=cfg, run_id=run_id))
    _active_benchmark_tasks.add(task)
    task.add_done_callback(_active_benchmark_tasks.discard)
    response.status_code = 202
    return {
        "status": "RUNNING",
        "endpoint_id": endpoint.id,
        "endpoint_name": endpoint.name,
        "experiment_id": exp_id,
        "run_id": run_id,
        "total_requests": data.total_requests,
        "concurrency": data.concurrency,
    }


@router.get(
    "/endpoints/{endpoint_id}/requests/{request_id}", response_model=RequestSchema
)
def get_request(
    endpoint_id: str,
    request_id: str,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    load_readable(db, actor, ENDPOINTS, endpoint_id)
    request = db.get(EndpointRequest, request_id)
    if request is None or request.endpoint_id != endpoint_id:
        raise HTTPException(status_code=404, detail="Request not found")
    return RequestSchema.of(request)


@router.get("/endpoints/{endpoint_id}/keys", response_model=list[EndpointApiKeySchema])
def list_endpoint_keys(
    endpoint_id: str,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
):
    """List scoped OpenAI-compatible API keys for an inference endpoint."""
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id)
    rows = (
        db.query(EndpointApiKey)
        .filter(EndpointApiKey.endpoint_id == endpoint.id)
        .order_by(EndpointApiKey.created_at.desc())
        .all()
    )
    return [EndpointApiKeySchema.model_validate(r) for r in rows]


@router.post("/endpoints/{endpoint_id}/keys", response_model=EndpointApiKeyCreatedSchema, status_code=201)
def create_endpoint_key(
    endpoint_id: str,
    data: EndpointApiKeyCreateSchema,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
):
    """Issue a new scoped ``xgpu_ep_...`` API key bound strictly to this endpoint."""
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id)
    row, raw_secret = endpoint_keys.issue_endpoint_key(
        db,
        endpoint,
        name=data.name,
        created_by_user_id=actor.user_id,
        rpm_limit=data.rpm_limit,
        ttl_seconds=data.ttl_seconds,
    )
    db.commit()
    db.refresh(row)
    return EndpointApiKeyCreatedSchema(
        **EndpointApiKeySchema.model_validate(row).model_dump(),
        api_key=raw_secret,
    )


@router.post("/endpoints/{endpoint_id}/keys/{key_id}/rotate", response_model=EndpointApiKeyCreatedSchema)
def rotate_endpoint_key_route(
    endpoint_id: str,
    key_id: str,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
):
    """Revoke ``key_id`` and issue a replacement secret for the same endpoint."""
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id)
    existing = db.get(EndpointApiKey, key_id)
    if existing is None or existing.endpoint_id != endpoint.id:
        raise HTTPException(status_code=404, detail="Endpoint API key not found")
    new_row, raw_secret = endpoint_keys.rotate_endpoint_key(
        db, existing, created_by_user_id=actor.user_id
    )
    db.commit()
    db.refresh(new_row)
    return EndpointApiKeyCreatedSchema(
        **EndpointApiKeySchema.model_validate(new_row).model_dump(),
        api_key=raw_secret,
    )


@router.delete("/endpoints/{endpoint_id}/keys/{key_id}", status_code=204)
def revoke_endpoint_key_route(
    endpoint_id: str,
    key_id: str,
    actor: Principal = Depends(_manager),
    db: Session = Depends(get_db),
):
    """Revoke an endpoint API key immediately."""
    endpoint = load_editable(db, actor, ENDPOINTS, endpoint_id)
    existing = db.get(EndpointApiKey, key_id)
    if existing is None or existing.endpoint_id != endpoint.id:
        raise HTTPException(status_code=404, detail="Endpoint API key not found")
    endpoint_keys.revoke_endpoint_key(db, existing)
    db.commit()
    return Response(status_code=204)


# --- OpenAI-compatible /v1/models, /v1/chat/completions, /v1/completions & /v1/embeddings -------


def _openai_model_card(db: Session, endpoint: InferenceEndpoint) -> OpenAiModelSchema:
    replica_statuses, _is_loading, _progress = _present_replicas(db, endpoint)
    ready = any(r.ready for r in replica_statuses)
    params = endpoint.params or {}
    return OpenAiModelSchema(
        id=endpoint.name,
        created=int(endpoint.created_at.timestamp()) if endpoint.created_at else int(time.time()),
        xgpu_endpoint_id=endpoint.id,
        runtime=str(params.get("runtime") or "simple-transformers"),
        task=str(params.get("task") or "text-generation"),
        ready=ready,
        replicas=len(replica_statuses),
    )


@router.get("/v1/models", response_model=OpenAiModelListSchema)
def openai_list_models(
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible model catalog listing accessible inference endpoints (Cursor / OpenWebUI / LangChain)."""
    query = visible(db, actor, ENDPOINTS)
    if actor.endpoint_id is not None:
        query = query.filter(InferenceEndpoint.id == actor.endpoint_id)
    endpoints = query.order_by(InferenceEndpoint.created_at.desc()).all()
    return OpenAiModelListSchema(data=[_openai_model_card(db, ep) for ep in endpoints])


@router.get("/v1/models/{model_id:path}", response_model=OpenAiModelSchema)
def openai_get_model(
    model_id: str,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible single-model lookup by endpoint name or id."""
    endpoint = _resolve_endpoint_by_model(db, actor, model_id)
    return _openai_model_card(db, endpoint)


class TextCompletionCreateSchema(BaseModel):
    model: str = Field(min_length=1, max_length=200, description="Endpoint id or readable endpoint name")
    prompt: str | list[str]
    stream: bool = False
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stop: str | list[str] | None = None
    wait_seconds: float = Field(default=300.0, ge=0.0, le=600.0)
    routing_key: str | None = Field(default=None, max_length=128)


class ChatMessageSchema(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(max_length=100_000)


class ChatCompletionCreateSchema(BaseModel):
    model: str = Field(min_length=1, max_length=200, description="Endpoint id or readable endpoint name")
    messages: list[ChatMessageSchema] = Field(min_length=1, max_length=256)
    stream: bool = False
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    wait_seconds: float = Field(default=300.0, ge=0.0, le=600.0)
    routing_key: str | None = Field(default=None, max_length=128)


class EmbeddingsCreateSchema(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    input: str | list[str]
    wait_seconds: float = Field(default=30.0, ge=0.0, le=120.0)
    routing_key: str | None = Field(default=None, max_length=128)


@router.post("/v1/chat/completions")
async def chat_completions(  # noqa: C901, PLR0915
    data: ChatCompletionCreateSchema,
    http_request: Request,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible chat completions with live token-by-token SSE streaming (I02 + I03)."""
    started_at = time.perf_counter()
    endpoint = _resolve_endpoint_by_model(db, actor, data.model)
    prompt = "\n".join(f"{m.role}: {m.content}" for m in data.messages)
    req_payload = {
        "prompt": prompt,
        "messages": [m.model_dump() for m in data.messages],
        "max_tokens": data.max_tokens,
        "max_new_tokens": data.max_tokens,
        "temperature": data.temperature,
        "stream": data.stream,
    }
    ep_req = service.submit_request(
        db, endpoint, req_payload, utcnow(), routing_key=data.routing_key
    )
    db.commit()
    request_id = ep_req.id
    revision_id = ep_req.revision_id
    max_wait = min(data.wait_seconds, get_settings().endpoint_max_wait_seconds)

    if data.stream:

        def _cancel_on_disconnect() -> None:
            with SessionLocal() as cancel_db:
                if service.cancel_request(cancel_db, request_id, utcnow()):
                    cancel_db.commit()

        def _sse_data(
            delta: dict,
            finish_reason: str | None = None,
            usage: dict[str, int] | None = None,
            timings: dict[str, Any] | None = None,
        ) -> str:
            evt: dict[str, Any] = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": data.model,
                "revision_id": revision_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
            if usage is not None:
                evt["usage"] = usage
            if timings is not None:
                evt["timings"] = timings
            return f"data: {json.dumps(evt)}\n\n"

        def _poll_request():
            with SessionLocal() as poll_db:
                row = poll_db.get(EndpointRequest, request_id)
                if row is None:
                    return None
                return list(row.stream_chunks or []), row.status, row.output, row.error

        def _terminal_frames(
            status: RequestStatus, state: dict, output: Any, err: str | None
        ) -> list[str] | None:
            if status == RequestStatus.DONE:
                frames: list[str] = []
                if state["sent"] == 0 and isinstance(output, dict) and output.get("text"):
                    frames.append(_sse_data({"content": str(output["text"])}))
                elapsed_s = max(0.0, time.perf_counter() - started_at)
                _observe_inference_metrics(output, elapsed_s=elapsed_s, observe_ttft=not state["ttft"])
                usage, timings = _extract_usage_and_timings(
                    output, elapsed_s=elapsed_s, ttft_s=state.get("ttft_s")
                )
                frames.extend(
                    [_sse_data({}, finish_reason="stop", usage=usage, timings=timings), "data: [DONE]\n\n"]
                )
                return frames
            if status == RequestStatus.FAILED:
                return [
                    f"data: {json.dumps({'id': request_id, 'error': err or 'inference failed'})}\n\n",
                    "data: [DONE]\n\n",
                ]
            return None

        def _drain_chunks(chunks: list[str], state: dict) -> list[str]:
            if state["sent"] >= len(chunks):
                return []
            if not state["ttft"]:
                ttft_s = max(0.0, time.perf_counter() - started_at)
                inference_ttft_seconds.observe(ttft_s)
                state["ttft"] = True
                state["ttft_s"] = ttft_s
            new_chunks = chunks[state["sent"] :]
            state["sent"] += len(new_chunks)
            return [_sse_data({"content": tok}) for tok in new_chunks]

        def _next_sse_batch(state: dict, idle_deadline: float, hard_deadline: float) -> tuple[list[str], bool, bool]:
            polled = _poll_request()
            if polled is None:
                return [], True, False
            chunks, status, output, err = polled
            frames = _drain_chunks(chunks, state)
            got_new = bool(frames)
            if (
                status == RequestStatus.DONE
                and isinstance(output, dict)
                and "tokens" in output
                and "timings" not in output
                and state.get("enrich_waits", 0) < 10
            ):
                state["enrich_waits"] = state.get("enrich_waits", 0) + 1
                return frames, False, got_new
            terminal = _terminal_frames(status, state, output, err)
            if terminal is not None:
                return frames + terminal, True, got_new
            if not got_new and time.monotonic() >= min(idle_deadline, hard_deadline):
                _cancel_on_disconnect()
                return [_sse_data({}, finish_reason="length"), "data: [DONE]\n\n"], True, False
            return frames, False, got_new

        async def _sse_generator():
            state = {"sent": 0, "ttft": False, "finished": False}
            now_mono = time.monotonic()
            idle_deadline = now_mono + max_wait
            hard_deadline = now_mono + max(max_wait, float(get_settings().endpoint_request_timeout_seconds))
            last_activity = now_mono
            try:
                while not await http_request.is_disconnected():
                    frames, done, got_new = _next_sse_batch(state, idle_deadline, hard_deadline)
                    if got_new:
                        now_mono = time.monotonic()
                        idle_deadline, last_activity = now_mono + max_wait, now_mono
                    for frame in frames:
                        yield frame
                    if done:
                        state["finished"] = True
                        return
                    if time.monotonic() - last_activity >= 15.0:
                        last_activity = time.monotonic()
                        yield ": keepalive\n\n"
                    await asyncio.sleep(POLL_SECONDS)
                _cancel_on_disconnect()
            except (asyncio.CancelledError, GeneratorExit):
                if not state["finished"]:
                    _cancel_on_disconnect()
                raise

        # X-Accel-Buffering: nginx (frontend proxy, ingress-nginx) must not hold back SSE tokens
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if revision_id:
            headers["X-XGPU-Revision-Id"] = revision_id
        return StreamingResponse(_sse_generator(), media_type="text/event-stream", headers=headers)

    deadline = time.monotonic() + max_wait
    while True:
        db.expire_all()
        done_req = db.get(EndpointRequest, request_id)
        if done_req.status not in REQUEST_OPEN or time.monotonic() >= deadline:
            break
        db.rollback()
        await asyncio.sleep(POLL_SECONDS)
    if revision_id:
        response.headers["X-XGPU-Revision-Id"] = revision_id
    if done_req.status in REQUEST_OPEN:
        response.status_code = 202
        return {"id": done_req.id, "status": done_req.status.value, "revision_id": revision_id}
    if done_req.status == RequestStatus.FAILED:
        raise HTTPException(status_code=502, detail=done_req.error or "Inference failed")
    elapsed_s = max(0.0, time.perf_counter() - started_at)
    _observe_inference_metrics(done_req.output, elapsed_s=elapsed_s)
    usage, timings = _extract_usage_and_timings(done_req.output, elapsed_s=elapsed_s)
    text = (done_req.output or {}).get("text", "") if isinstance(done_req.output, dict) else str(done_req.output)
    payload: dict[str, Any] = {
        "id": done_req.id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": data.model,
        "revision_id": revision_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "timings": timings,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


async def _await_request_async(db: Session, request_id: str, max_wait: float) -> EndpointRequest:
    deadline = time.monotonic() + max_wait
    while True:
        db.expire_all()
        done_req = db.get(EndpointRequest, request_id)
        if done_req.status not in REQUEST_OPEN or time.monotonic() >= deadline:
            return done_req
        db.rollback()
        await asyncio.sleep(POLL_SECONDS)


def _format_text_completion_response(
    done_req: EndpointRequest,
    *,
    model: str,
    revision_id: str | None,
    elapsed_s: float,
    stream: bool,
):
    _observe_inference_metrics(done_req.output, elapsed_s=elapsed_s)
    usage, timings = _extract_usage_and_timings(done_req.output, elapsed_s=elapsed_s)
    text = (done_req.output or {}).get("text", "") if isinstance(done_req.output, dict) else str(done_req.output)
    created_ts = int(time.time())
    if stream:
        chunk: dict[str, Any] = {
            "id": done_req.id,
            "object": "text_completion",
            "created": created_ts,
            "model": model,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        }
        if usage is not None:
            chunk["usage"] = usage

        async def _single_sse():
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _single_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    payload: dict[str, Any] = {
        "id": done_req.id,
        "object": "text_completion",
        "created": created_ts,
        "model": model,
        "revision_id": revision_id,
        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        "timings": timings,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


@router.post("/v1/completions")
async def text_completions(
    data: TextCompletionCreateSchema,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible legacy text completions (Continue / FIM / LangChain)."""
    started_at = time.perf_counter()
    endpoint = _resolve_endpoint_by_model(db, actor, data.model)
    prompt_str = data.prompt if isinstance(data.prompt, str) else "\n".join(str(p) for p in data.prompt)
    req_payload: dict[str, Any] = {
        "prompt": prompt_str,
        "max_tokens": data.max_tokens,
        "max_new_tokens": data.max_tokens,
        "temperature": data.temperature,
        "stream": False,
    }
    if data.stop is not None:
        req_payload["stop"] = data.stop
    ep_req = service.submit_request(db, endpoint, req_payload, utcnow(), routing_key=data.routing_key)
    db.commit()
    max_wait = min(data.wait_seconds, get_settings().endpoint_max_wait_seconds)
    done_req = await _await_request_async(db, ep_req.id, max_wait)
    if ep_req.revision_id:
        response.headers["X-XGPU-Revision-Id"] = ep_req.revision_id
    if done_req.status in REQUEST_OPEN:
        response.status_code = 202
        return {"id": done_req.id, "status": done_req.status.value, "revision_id": ep_req.revision_id}
    if done_req.status == RequestStatus.FAILED:
        raise HTTPException(status_code=502, detail=done_req.error or "Inference failed")
    return _format_text_completion_response(
        done_req,
        model=data.model,
        revision_id=ep_req.revision_id,
        elapsed_s=max(0.0, time.perf_counter() - started_at),
        stream=data.stream,
    )


@router.post("/v1/embeddings")
def create_embeddings(
    data: EmbeddingsCreateSchema,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    endpoint = _resolve_endpoint_by_model(db, actor, data.model)
    texts = [data.input] if isinstance(data.input, str) else list(data.input)
    ep_req = service.submit_request(
        db,
        endpoint,
        {"text": texts[0] if len(texts) == 1 else texts, "texts": texts},
        utcnow(),
        routing_key=data.routing_key,
    )
    db.commit()
    if ep_req.revision_id:
        response.headers["X-XGPU-Revision-Id"] = ep_req.revision_id
    done_req = _wait_for(
        db, ep_req.id, min(data.wait_seconds, get_settings().endpoint_max_wait_seconds)
    )
    if done_req.status in REQUEST_OPEN:
        response.status_code = 202
        return {"id": done_req.id, "status": done_req.status.value, "revision_id": ep_req.revision_id}
    if done_req.status == RequestStatus.FAILED:
        raise HTTPException(status_code=502, detail=done_req.error or "Embedding inference failed")
    out = done_req.output or {}
    if isinstance(out, dict) and "embeddings" in out:
        vectors = out["embeddings"]
    elif isinstance(out, dict) and "embedding" in out:
        vectors = [out["embedding"]]
    else:
        vectors = []
    prompt_tokens = sum(len(t.split()) for t in texts)
    return format_embeddings_response(model=data.model, vectors=vectors, prompt_tokens=prompt_tokens)


class OptimizePlanRequestSchema(BaseModel):
    ai_model_id: int
    pool_id: int | None = None
    target_context_length: int = Field(default=4096, ge=512, le=131072)
    prefer_throughput: bool = True


@router.post("/endpoints/optimize-plan")
def compute_endpoint_optimize_plan(
    data: OptimizePlanRequestSchema,
    actor: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """Auto-Optimizer & GPU Profiler: recommend runtime, quantization, KV-cache, sharding & draft model."""
    return build_optimization_plan(
        db,
        actor,
        storage,
        ai_model_id=data.ai_model_id,
        pool_id=data.pool_id,
        target_context_length=data.target_context_length,
        prefer_throughput=data.prefer_throughput,
    )


class ImageGenerationOpenAiSchema(BaseModel):
    model: str = Field(min_length=1, max_length=256)
    prompt: str = Field(min_length=1, max_length=4000)
    n: int = Field(default=1, ge=1, le=8)
    size: str = Field(default="512x512")
    response_format: str = Field(default="url", description="url | b64_json")
    steps: int | None = Field(default=None, ge=1, le=100)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    wait_seconds: float = Field(default=120.0, ge=0.0, le=300.0)


def _parse_image_size(size: str) -> tuple[int, int]:
    parts = size.lower().split("x")
    if len(parts) != 2:
        return 512, 512
    try:
        w, h = int(parts[0]), int(parts[1])
        w = max(64, min(2048, (w // 8) * 8))
        h = max(64, min(2048, (h // 8) * 8))
        return w, h
    except ValueError:
        return 512, 512


def _resolve_diffusion_model(db: Session, actor: Principal, model_ref: str) -> AiModel:
    models = visible(db, actor, AI_MODELS).all()
    if model_ref.isdigit():
        mid = int(model_ref)
        found = next((m for m in models if m.id == mid), None)
        if found is not None:
            return found
    found = next((m for m in models if m.name == model_ref), None)
    if found is None:
        found = next((m for m in models if model_ref.lower() in (m.name or "").lower()), None)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Diffusion model {model_ref!r} not found")
    return found


@router.post("/v1/images/generations")
async def openai_images_generations(
    data: ImageGenerationOpenAiSchema,
    response: Response,
    actor: Principal = Depends(require_principal("jobs:submit")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """OpenAI-compatible POST /v1/images/generations backed by XGPU image-generation GPU jobs."""
    ai_model = _resolve_diffusion_model(db, actor, data.model)
    width, height = _parse_image_size(data.size)
    is_fast = any(tok in (ai_model.name or "").lower() for tok in ("turbo", "lightning", "lcm", "schnell"))
    steps = data.steps if data.steps is not None else (4 if is_fast else 25)
    guidance = data.guidance_scale if data.guidance_scale is not None else (0.0 if is_fast else 7.0)
    user = principal_user(actor)
    target_pid = resolve_target_project(db, actor, None)

    job = jobs.submit_job(
        db,
        storage,
        user,
        "image-generation",
        {
            "ai_model_id": ai_model.id,
            "mode": "txt2img",
            "prompts": [data.prompt],
            "images": data.n,
            "images_per_task": data.n,
            "steps": steps,
            "guidance_scale": guidance,
            "width": width,
            "height": height,
            "seed": data.seed,
        },
        project_id=target_pid,
    )
    db.commit()

    deadline = time.monotonic() + data.wait_seconds
    cur_job = job
    while time.monotonic() < deadline and cur_job.status not in JOB_TERMINAL:
        await asyncio.sleep(0.5)
        db.expire_all()
        cur_job = db.get(Job, job.id) or cur_job

    if cur_job.status not in JOB_TERMINAL:
        response.status_code = 202
        return {"created": int(time.time()), "job_id": cur_job.id, "status": cur_job.status.value, "data": []}
    if cur_job.status != JobStatus.SUCCEEDED:
        raise HTTPException(status_code=502, detail=cur_job.error or "Image generation failed")

    prefix = (cur_job.result or {}).get("path") or ""
    img_keys = sorted(k for k in storage.list(prefix) if k.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    items: list[dict[str, Any]] = []
    for key in img_keys[: data.n]:
        if data.response_format == "b64_json":
            b64 = base64.b64encode(storage.read(key, 16 * 1024 * 1024)).decode("ascii")
            items.append({"b64_json": b64, "revised_prompt": data.prompt})
        else:
            items.append({"url": storage.presign_get(key), "revised_prompt": data.prompt})
    return {"created": int(time.time()), "job_id": cur_job.id, "data": items}


@router.post("/v1/audio/transcriptions")
async def openai_audio_transcriptions(
    request: Request,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible POST /v1/audio/transcriptions (accepts multipart form file or JSON audio_base64)."""
    ctype = (request.headers.get("content-type") or "").lower()
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        model_name = str(form.get("model") or "").strip()
        language = str(form.get("language") or "").strip() or None
        prompt = str(form.get("prompt") or "").strip() or None
        upload = form.get("file")
        if not model_name or upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=422, detail="multipart form requires 'model' and 'file'")
        raw_audio = await upload.read()
        if len(raw_audio) > 3 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio file exceeds 3 MiB limit")
        audio_b64 = base64.b64encode(raw_audio).decode("ascii")
        wait_seconds = 60.0
    else:
        body = await request.json()
        model_name = str(body.get("model") or "").strip()
        audio_b64 = str(body.get("audio_base64") or "").strip()
        language = body.get("language")
        prompt = body.get("prompt")
        wait_seconds = float(body.get("wait_seconds") or 60.0)
        if not model_name or not audio_b64:
            raise HTTPException(status_code=422, detail="JSON body requires 'model' and 'audio_base64'")

    endpoint = _resolve_endpoint_by_model(db, actor, model_name)
    req_payload: dict[str, Any] = {"audio_base64": audio_b64}
    if language:
        req_payload["language"] = language
    if prompt:
        req_payload["prompt"] = prompt
    ep_req = service.submit_request(db, endpoint, req_payload, utcnow())
    db.commit()
    if ep_req.revision_id:
        response.headers["X-XGPU-Revision-Id"] = ep_req.revision_id
    done_req = await _await_request_async(db, ep_req.id, min(wait_seconds, get_settings().endpoint_max_wait_seconds))
    if done_req.status in REQUEST_OPEN:
        response.status_code = 202
        return {"id": done_req.id, "status": done_req.status.value}
    if done_req.status == RequestStatus.FAILED:
        raise HTTPException(status_code=502, detail=done_req.error or "Transcription failed")
    out = done_req.output if isinstance(done_req.output, dict) else {"text": str(done_req.output or "")}
    text = str(out.get("text") or out.get("transcript") or out.get("transcription") or "")
    return {"text": text, "model": model_name, "revision_id": ep_req.revision_id}


# --- agent side: a replica's agent claims requests, streams chunks and sends answers back --------


class ClaimSchema(BaseModel):
    limit: int = Field(default=4, ge=1, le=64)
    wait_seconds: float = Field(default=20, ge=0, le=MAX_CLAIM_WAIT)


class AnswerSchema(BaseModel):
    id: str
    output: Any = None
    error: str | None = Field(default=None, max_length=10_000)

    @field_validator("output")
    @classmethod
    def _output_size(cls, value: Any) -> Any:
        return _small(value, "output")


class AnswersSchema(BaseModel):
    answers: list[AnswerSchema] = Field(max_length=64)


class StreamChunkSchema(BaseModel):
    request_id: str
    tokens: list[str] = Field(default_factory=list, max_length=256)
    done: bool = False
    error: str | None = Field(default=None, max_length=10_000)


def _replica_attempt(db: Session, server: Server, attempt_id: int):
    attempt = jobs.lock_attempt(db, attempt_id)
    if attempt is None or attempt.server_id != server.id:
        raise HTTPException(status_code=404, detail="Attempt not found")
    return attempt


@agent_router.post("/attempts/{attempt_id}/requests")
def claim(
    attempt_id: int,
    data: ClaimSchema,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    """Long poll: the oldest pending requests of the replica's endpoint, as soon as there are any.
    ``stop`` tells the agent the attempt ended (replica cancelled), and ``cancelled_request_ids``
    propagates client-side SSE disconnects to the running worker."""
    deadline = time.monotonic() + data.wait_seconds
    while True:
        attempt = _replica_attempt(db, server, attempt_id)
        if attempt.status not in ATTEMPT_ACTIVE:
            db.rollback()
            return {"requests": [], "cancelled_request_ids": [], "stop": True}
        found = service.claim_requests(db, attempt, data.limit, utcnow())
        payload = [{"id": request.id, "input": request.input} for request in found]
        cancelled = service.cancelled_requests_for_attempt(db, attempt.id)
        db.commit()
        if payload or cancelled or time.monotonic() >= deadline:
            return {"requests": payload, "cancelled_request_ids": cancelled, "stop": False}
        time.sleep(POLL_SECONDS)


@agent_router.post("/attempts/{attempt_id}/chunks")
def stream_chunks(
    attempt_id: int,
    data: StreamChunkSchema,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    """Push incremental generated tokens for a claimed streaming request (SSE)."""
    attempt = _replica_attempt(db, server, attempt_id)
    ok = service.append_stream_chunks(
        db,
        attempt,
        data.request_id,
        data.tokens,
        done=data.done,
        error=data.error,
        now=utcnow(),
    )
    cancelled = service.cancelled_requests_for_attempt(db, attempt.id)
    db.commit()
    return {"accepted": ok, "cancelled": not ok, "cancelled_request_ids": cancelled}


@agent_router.post("/attempts/{attempt_id}/responses")
def answer(
    attempt_id: int,
    data: AnswersSchema,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    attempt = _replica_attempt(db, server, attempt_id)
    now = utcnow()
    accepted = [
        a.id
        for a in data.answers
        if service.answer_request(db, attempt, a.id, a.output, a.error, now)
    ]
    db.commit()
    return {"accepted": accepted}
