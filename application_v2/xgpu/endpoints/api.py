"""Inference endpoints: create, invoke, canary rollouts, benchmarks, scoped API keys & auto-optimizer.

OpenAI-compatible routes live in ``api_openai.py``; agent replica relay routes live in ``api_agent.py``;
schemas and shared helpers live in ``api_schemas.py`` and ``api_helpers.py``.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from xgpu.auth.deps import principal_user, require_principal
from xgpu.auth.principal import Principal
from xgpu.authz.guards import load_editable, load_readable
from xgpu.authz.policy import ENDPOINTS, visible
from xgpu.clock import utcnow
from xgpu.config import get_settings
from xgpu.db import get_db
from xgpu.endpoints import keys as endpoint_keys
from xgpu.endpoints import service
from xgpu.endpoints.api_agent import agent_router
from xgpu.endpoints.api_helpers import (
    _assert_endpoint_key_scope,
    _extract_stage_from_log,
    _node_loading_status,
    _observe_inference_metrics,
    _present,
    _present_revision,
    _wait_for,
)
from xgpu.endpoints.api_openai import router as openai_router
from xgpu.endpoints.api_schemas import (
    EndpointApiKeyCreatedSchema,
    EndpointApiKeyCreateSchema,
    EndpointApiKeySchema,
    EndpointCreateSchema,
    EndpointRevisionCreateSchema,
    EndpointRevisionSchema,
    EndpointSchema,
    InvokeSchema,
    RequestSchema,
    RollbackSchema,
    TrafficWeightsSchema,
)
from xgpu.endpoints.benchmark import BenchmarkConfig, create_benchmark_run, execute_endpoint_benchmark
from xgpu.endpoints.models import REQUEST_OPEN, EndpointApiKey, EndpointRequest, InferenceEndpoint, RequestStatus
from xgpu.endpoints.optimizer import build_optimization_plan
from xgpu.storage.base import Storage
from xgpu.storage.deps import get_storage
from xgpu.tenancy.service import resolve_target_project
from xgpu.web.pagination import Page, PageParams, paginate
from xgpu.workloads.base import WorkloadError

__all__ = ["agent_router", "router", "_extract_stage_from_log", "_node_loading_status"]

router = APIRouter(tags=["endpoints"])

_invoker = require_principal("inference:invoke")
_manager = require_principal("endpoints:manage")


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


# --- Synchronous invoke, benchmark, scoped API keys & auto-optimizer -----------------------------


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


@router.get("/endpoints/{endpoint_id}/requests/{request_id}", response_model=RequestSchema)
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


router.include_router(openai_router)
