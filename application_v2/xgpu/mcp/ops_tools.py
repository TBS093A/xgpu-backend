"""Extended Core MCP tools: jobs, pipelines, storage quotas/cleanup, compute pools, experiments & endpoint keys."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.authz.policy import ENDPOINTS, JOBS, PIPELINES, can_edit, can_read, visible
from xgpu.catalog.storage_stats import (
    VALID_CLEANUP_CATEGORIES,
    cleanup_stale_artifacts,
    compute_storage_stats,
    find_stale_artifacts,
)
from xgpu.clock import utcnow
from xgpu.compute.models import ComputePool
from xgpu.compute.pools import can_use_pool
from xgpu.endpoints import keys as endpoint_keys
from xgpu.endpoints.models import EndpointApiKey, InferenceEndpoint
from xgpu.errors import AccessDeniedError, InvalidInputError, NotFoundError
from xgpu.experiments.models import Experiment
from xgpu.jobs import service as jobs_service
from xgpu.jobs.domain import JobStatus
from xgpu.jobs.models import Job
from xgpu.pipelines import service as pipelines_service
from xgpu.pipelines.models import Pipeline
from xgpu.storage.base import Storage
from xgpu.tenancy.service import resolve_target_project


def _require_user(principal: Principal):
    if principal.user is None:
        raise AccessDeniedError("This operation requires a user-backed credential")
    return principal.user


# --- Jobs ----------------------------------------------------------------------------------------


def handle_list_jobs(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    limit = max(1, min(int(args.get("limit") or 30), 100))
    status = args.get("status")
    query = visible(db, principal, JOBS)
    if status:
        query = query.filter(Job.status == JobStatus(str(status).upper()))
    rows = query.order_by(Job.created_at.desc()).limit(limit).all()
    return {
        "jobs": [
            {
                "id": j.id,
                "workload_type": j.workload_type,
                "status": j.status.value,
                "progress": round(
                    sum(t.progress for t in j.tasks if not t.is_check) / max(1, len([t for t in j.tasks if not t.is_check])),
                    4,
                ),
                "result": j.result,
                "error": j.error,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            }
            for j in rows
        ]
    }


def handle_get_job(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    job = db.get(Job, str(args["job_id"]))
    if job is None or not can_read(db, principal, job, JOBS):
        raise NotFoundError("Job not found")
    return {
        "id": job.id,
        "workload_type": job.workload_type,
        "status": job.status.value,
        "params": {k: v for k, v in (job.params or {}).items() if not str(k).startswith("_")},
        "result": job.result,
        "error": job.error,
        "tasks": [
            {"id": t.id, "index": t.index, "status": t.status.value, "progress": t.progress, "error": t.error}
            for t in job.tasks
        ],
    }


def handle_submit_job(db: Session, principal: Principal, storage: Storage, _hf: Any, args: dict[str, Any], project_id: int | None) -> dict[str, Any]:
    user = _require_user(principal)
    target_pid = resolve_target_project(db, principal, args.get("project_id") or project_id)
    job = jobs_service.submit_job(
        db,
        storage,
        user,
        str(args["workload_type"]),
        dict(args.get("params") or {}),
        priority=int(args.get("priority") or 0),
        placement=args.get("placement"),
        project_id=target_pid,
    )
    db.commit()
    return {"id": job.id, "workload_type": job.workload_type, "status": job.status.value}


def handle_cancel_job(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    job = db.get(Job, str(args["job_id"]))
    if job is None or not can_edit(principal, job, db=db):
        raise NotFoundError("Job not found")
    jobs_service.cancel_job(db, job, utcnow())
    db.commit()
    return {"id": job.id, "status": job.status.value}


# --- Pipelines -----------------------------------------------------------------------------------


def handle_list_pipelines(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    limit = max(1, min(int(args.get("limit") or 20), 100))
    rows = visible(db, principal, PIPELINES).order_by(Pipeline.created_at.desc()).limit(limit).all()
    return {
        "pipelines": [
            {
                "id": p.id,
                "name": p.name,
                "mode": p.mode,
                "status": p.status.value if hasattr(p.status, "value") else str(p.status),
                "steps": [s.get("workload_type") for s in (p.steps or [])],
                "error": p.error,
            }
            for p in rows
        ]
    }


def handle_submit_pipeline(db: Session, principal: Principal, storage: Storage, _hf: Any, args: dict[str, Any], project_id: int | None) -> dict[str, Any]:
    user = _require_user(principal)
    target_pid = resolve_target_project(db, principal, args.get("project_id") or project_id)
    pipe = pipelines_service.create_pipeline(
        db,
        storage,
        user,
        list(args["steps"]),
        name=args.get("name"),
        priority=int(args.get("priority") or 0),
        project_id=target_pid,
    )
    db.commit()
    return {"id": pipe.id, "name": pipe.name, "mode": pipe.mode, "status": pipe.status.value}


def handle_cancel_pipeline(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    pipe = db.get(Pipeline, str(args["pipeline_id"]))
    if pipe is None or not can_edit(principal, pipe, db=db):
        raise NotFoundError("Pipeline not found")
    pipelines_service.cancel_pipeline(db, pipe, utcnow())
    db.commit()
    return {"id": pipe.id, "status": pipe.status.value}


# --- Storage stats & cleanup ---------------------------------------------------------------------


def handle_storage_stats(db: Session, principal: Principal, storage: Storage, _hf: Any, args: dict[str, Any], project_id: int | None) -> dict[str, Any]:
    return compute_storage_stats(db, principal, storage, project_id=args.get("project_id") or project_id)


def handle_preview_storage_cleanup(db: Session, principal: Principal, storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    plan = find_stale_artifacts(
        db,
        principal,
        storage,
        min_age_hours=float(args.get("min_age_hours", 24.0)),
        include_failed_jobs=bool(args.get("include_failed_jobs", True)),
    )
    plan.pop("_keys", None)
    return plan


def handle_run_storage_cleanup(db: Session, principal: Principal, storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    cats = args.get("categories")
    cat_set: set[str] | None = None
    if cats is not None:
        unknown = [c for c in cats if c not in VALID_CLEANUP_CATEGORIES]
        if unknown:
            raise InvalidInputError(f"Unknown cleanup categories: {unknown}")
        cat_set = set(cats)
    return cleanup_stale_artifacts(
        db,
        principal,
        storage,
        min_age_hours=float(args.get("min_age_hours", 24.0)),
        include_failed_jobs=bool(args.get("include_failed_jobs", True)),
        categories=cat_set,
        dry_run=bool(args.get("dry_run", False)),
    )


# --- Pools, Experiments & Endpoint Keys ----------------------------------------------------------


def handle_list_pools(db: Session, principal: Principal, _storage: Storage, _hf: Any, _args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    all_pools = db.query(ComputePool).order_by(ComputePool.id.asc()).all()
    rows = (
        all_pools
        if principal.is_admin
        else [p for p in all_pools if principal.user is not None and can_use_pool(p, principal.user)]
    )
    return {
        "pools": [
            {
                "id": p.id,
                "name": p.name,
                "region": p.region,
                "workload_kind": p.workload_kind.value if hasattr(p.workload_kind, "value") else str(p.workload_kind),
                "access_policy": p.access_policy.value if hasattr(p.access_policy, "value") else str(p.access_policy),
                "server_ids": [s.id for s in p.servers],
            }
            for p in rows
        ]
    }


def handle_list_experiments(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    limit = max(1, min(int(args.get("limit") or 30), 100))
    query = db.query(Experiment)
    if not principal.is_admin and principal.user_id is not None:
        query = query.filter(Experiment.user_id == principal.user_id)
    rows = query.order_by(Experiment.created_at.desc()).limit(limit).all()
    return {
        "experiments": [
            {"id": e.id, "name": e.name, "project_id": e.project_id, "run_count": len(e.runs)}
            for e in rows
        ]
    }


def handle_list_endpoint_keys(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    ep = db.get(InferenceEndpoint, str(args["endpoint_id"]))
    if ep is None or not can_edit(principal, ep, db=db):
        raise NotFoundError("Endpoint not found")
    rows = db.query(EndpointApiKey).filter(EndpointApiKey.endpoint_id == ep.id).order_by(EndpointApiKey.created_at.desc()).all()
    return {
        "keys": [
            {
                "id": k.id,
                "name": k.name,
                "key_prefix": k.key_prefix,
                "request_count": int(k.request_count or 0),
                "revoked": k.revoked_at is not None,
            }
            for k in rows
        ]
    }


def handle_create_endpoint_key(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    ep = db.get(InferenceEndpoint, str(args["endpoint_id"]))
    if ep is None or not can_edit(principal, ep, db=db):
        raise NotFoundError("Endpoint not found")
    row, secret = endpoint_keys.issue_endpoint_key(
        db,
        ep,
        name=str(args["name"]),
        created_by_user_id=principal.user_id,
        rpm_limit=args.get("rpm_limit"),
    )
    db.commit()
    return {"id": row.id, "name": row.name, "key_prefix": row.key_prefix, "api_key": secret, "endpoint_id": ep.id}


def handle_revoke_endpoint_key(db: Session, principal: Principal, _storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    ep = db.get(InferenceEndpoint, str(args["endpoint_id"]))
    if ep is None or not can_edit(principal, ep, db=db):
        raise NotFoundError("Endpoint not found")
    key = db.get(EndpointApiKey, str(args["key_id"]))
    if key is None or key.endpoint_id != ep.id:
        raise NotFoundError("Endpoint API key not found")
    endpoint_keys.revoke_endpoint_key(db, key)
    db.commit()
    return {"id": key.id, "revoked": True}


def handle_list_endpoints_openai(db: Session, principal: Principal, _storage: Storage, _hf: Any, _args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    eps = visible(db, principal, ENDPOINTS).order_by(InferenceEndpoint.created_at.desc()).all()
    return {"models": [{"id": ep.name, "endpoint_id": ep.id, "runtime": (ep.params or {}).get("runtime")} for ep in eps]}


def handle_optimize_endpoint_plan(db: Session, principal: Principal, storage: Storage, _hf: Any, args: dict[str, Any], _pid: int | None) -> dict[str, Any]:
    from xgpu.endpoints.optimizer import build_optimization_plan

    return build_optimization_plan(
        db,
        principal,
        storage,
        ai_model_id=int(args["ai_model_id"]),
        pool_id=int(args["pool_id"]) if args.get("pool_id") is not None else None,
        target_context_length=int(args.get("target_context_length") or 4096),
        prefer_throughput=bool(args.get("prefer_throughput", True)),
    )


def handle_run_eval_arena(db: Session, principal: Principal, storage: Storage, _hf: Any, args: dict[str, Any], project_id: int | None) -> dict[str, Any]:
    from xgpu.experiments.arena import run_eval_arena

    return run_eval_arena(
        db,
        principal,
        storage,
        name=str(args.get("name") or "MCP Eval Arena"),
        candidate_endpoint_ids=list(args["candidate_endpoint_ids"]),
        prompts=args.get("prompts"),
        dataset_id=int(args["dataset_id"]) if args.get("dataset_id") is not None else None,
        judge_endpoint_id=args.get("judge_endpoint_id"),
        rubric=str(args.get("rubric") or "general"),
        custom_rubric=args.get("custom_rubric"),
        project_id=int(args["project_id"]) if args.get("project_id") is not None else project_id,
        max_tokens=int(args.get("max_tokens") or 256),
        temperature=float(args.get("temperature") or 0.2),
        save_to_experiment=bool(args.get("save_to_experiment", True)),
    )
