"""Built-in Core MCP tools exposed alongside enabled plugin operations.

Each core tool delegates directly to the exact same hexagonal domain service as the REST API
(no duplicate business logic, same scope checks, same ``xgpu.errors`` domain exceptions).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.authz.policy import AI_MODELS, ENDPOINTS, SERVERS, can_edit, can_read, visible
from xgpu.catalog.huggingface import (
    HuggingFaceClient,
    get_huggingface_pull,
    search_huggingface_models,
    start_huggingface_pull,
)
from xgpu.catalog.schemas import (
    AiModelPullResponseSchema,
    AiModelResponseSchema,
    HuggingFaceModelSummarySchema,
    HuggingFacePullCreateSchema,
)
from xgpu.clock import utcnow
from xgpu.compute.capabilities import list_capability_catalog, update_server_capabilities
from xgpu.compute.live import present_server, present_servers
from xgpu.compute.provisioning import create_server_provision, get_server_provision
from xgpu.compute.schemas import (
    ServerCapabilitiesUpdateSchema,
    ServerProvisionCreateSchema,
    ServerProvisionResponseSchema,
)
from xgpu.config import get_settings
from xgpu.endpoints import service as endpoints_service
from xgpu.endpoints.models import REQUEST_OPEN, EndpointRequest, InferenceEndpoint
from xgpu.errors import AccessDeniedError, InvalidInputError, NotFoundError
from xgpu.identity.models import User
from xgpu.storage.base import Storage
from xgpu.tenancy.service import require_project_access
from xgpu.workloads.base import WorkloadError


@dataclass(frozen=True)
class CoreMcpTool:
    name: str
    description: str
    required_scopes: tuple[str, ...]
    mode: str
    mutating: bool
    input_schema: dict[str, Any]
    handler: Callable[[Session, Principal, Storage, HuggingFaceClient, dict[str, Any], int | None], tuple[dict[str, Any], str]]


def _handle_search_huggingface(
    _db: Session,
    _principal: Principal,
    _storage: Storage,
    hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    _project_id: int | None,
) -> tuple[dict[str, Any], str]:
    query = str(arguments.get("query") or arguments.get("q") or "")
    task = str(arguments["task"]) if arguments.get("task") else None
    hf_token = str(arguments["hf_token"]) if arguments.get("hf_token") else None
    try:
        limit = int(arguments.get("limit", 12))
    except (TypeError, ValueError):
        raise InvalidInputError("Invalid integer argument for 'limit'") from None
    items = search_huggingface_models(hf_client, query=query, task=task, limit=limit, hf_token=hf_token)
    serialized = [HuggingFaceModelSummarySchema.model_validate(item).model_dump(mode="json") for item in items]
    return {"items": serialized, "count": len(serialized)}, f"Found {len(serialized)} Hugging Face model(s)"


def _handle_pull_huggingface(
    db: Session,
    principal: Principal,
    storage: Storage,
    hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    project_id: int | None,
) -> tuple[dict[str, Any], str]:
    merged = dict(arguments)
    if project_id is not None and "project_id" not in merged:
        merged["project_id"] = project_id
    try:
        req = HuggingFacePullCreateSchema.model_validate(merged)
    except PydanticValidationError as exc:
        raise InvalidInputError(str(exc)) from None
    model, pull = start_huggingface_pull(
        db,
        principal,
        storage,
        repo_id=req.repo_id,
        name=req.name,
        revision=req.revision,
        is_public=req.is_public,
        project_id=req.project_id,
        allow_patterns=req.allow_patterns or None,
        ignore_patterns=req.ignore_patterns or None,
        hf_token=req.hf_token,
        background=req.background,
        hf_client=hf_client,
    )
    structured = {
        "model": AiModelResponseSchema.model_validate(model).model_dump(mode="json"),
        "pull": AiModelPullResponseSchema.model_validate(pull).model_dump(mode="json"),
        "poll_url": f"/ai/models/pulls/{pull.id}",
    }
    summary = (
        f"Hugging Face pull {pull.id} for {pull.repo_id}@{pull.revision} -> model #{model.id}: "
        f"{pull.status} ({pull.files_done}/{pull.files_total} files)"
    )
    return structured, summary


def _handle_get_huggingface_pull(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    _project_id: int | None,
) -> tuple[dict[str, Any], str]:
    pull_id = str(arguments.get("pull_id") or "").strip()
    if not pull_id:
        raise InvalidInputError("Missing required argument 'pull_id'")
    pull = get_huggingface_pull(db, principal, pull_id)
    structured = AiModelPullResponseSchema.model_validate(pull).model_dump(mode="json")
    summary = (
        f"Hugging Face pull {pull.id} ({pull.repo_id}): {pull.status} "
        f"({pull.files_done}/{pull.files_total} files, {pull.bytes_downloaded} bytes)"
    )
    return structured, summary


def _handle_list_ai_models(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    project_id: int | None,
) -> tuple[dict[str, Any], str]:
    target_project = arguments.get("project_id", project_id)
    try:
        if target_project is not None:
            target_project = int(target_project)
        limit = min(max(int(arguments.get("limit", 50)), 1), 200)
    except (TypeError, ValueError):
        raise InvalidInputError("Invalid integer argument for 'project_id' or 'limit'") from None
    if target_project is not None:
        require_project_access(db, principal, target_project, write=False)
    rows = (
        visible(db, principal, AI_MODELS, project_id=target_project)
        .order_by(AI_MODELS.model.id.desc())
        .limit(limit)
        .all()
    )
    items = [AiModelResponseSchema.model_validate(row).model_dump(mode="json") for row in rows]
    return {"items": items, "count": len(items)}, f"Found {len(items)} AI model(s)"


def _handle_provision_server(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    _project_id: int | None,
) -> tuple[dict[str, Any], str]:
    raw_server_id = arguments.get("server_id")
    try:
        server_id = int(raw_server_id)
    except (TypeError, ValueError):
        raise InvalidInputError("Missing or invalid integer argument 'server_id'") from None
    payload = {k: v for k, v in arguments.items() if k != "server_id"}
    try:
        req = ServerProvisionCreateSchema.model_validate(payload)
    except PydanticValidationError as exc:
        raise InvalidInputError(str(exc)) from None
    row = create_server_provision(
        db,
        principal,
        server_id,
        kind=req.kind,
        preset=req.preset,
        python_version=req.python_version,
        torch_version=req.torch_version,
        packages=req.packages,
        image=req.image,
        tools=req.tools,
        version=req.version,
    )
    structured = {
        "provision": ServerProvisionResponseSchema.model_validate(row).model_dump(mode="json"),
        "poll_url": f"/servers/provisions/{row.id}",
    }
    return structured, f"Queued {row.kind} provision {row.id} on server #{row.server_id} ({row.status})"


def _handle_get_server_provision(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    _project_id: int | None,
) -> tuple[dict[str, Any], str]:
    provision_id = str(arguments.get("provision_id") or "").strip()
    if not provision_id:
        raise InvalidInputError("Missing required argument 'provision_id'")
    row = get_server_provision(db, principal, provision_id)
    structured = ServerProvisionResponseSchema.model_validate(row).model_dump(mode="json")
    return structured, f"Provision {row.id} on server #{row.server_id}: {row.status}"


def _handle_list_servers(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    _project_id: int | None,
) -> tuple[dict[str, Any], str]:
    try:
        limit = min(max(int(arguments.get("limit", 50)), 1), 200)
    except (TypeError, ValueError):
        raise InvalidInputError("Invalid integer argument for 'limit'") from None
    rows = visible(db, principal, SERVERS).order_by(SERVERS.model.id.asc()).limit(limit).all()
    items = [srv.model_dump(mode="json") for srv in present_servers(db, rows)]
    return {"items": items, "count": len(items)}, f"Found {len(items)} compute node(s)"


def _handle_update_server_capabilities(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    _project_id: int | None,
) -> tuple[dict[str, Any], str]:
    raw_server_id = arguments.get("server_id")
    if raw_server_id is None or isinstance(raw_server_id, bool):
        raise InvalidInputError("Missing or invalid integer argument 'server_id'")
    try:
        server_id = int(raw_server_id)
    except (TypeError, ValueError):
        raise InvalidInputError("Missing or invalid integer argument 'server_id'") from None
    payload = {k: v for k, v in arguments.items() if k != "server_id"}
    try:
        req = ServerCapabilitiesUpdateSchema.model_validate(payload)
    except PydanticValidationError as exc:
        raise InvalidInputError(str(exc)) from None
    server = update_server_capabilities(
        db,
        principal,
        server_id,
        capabilities=req.capabilities,
        add=req.add,
        remove=req.remove,
        reset_to_agent=req.reset_to_agent,
    )
    presented = present_server(db, server).model_dump(mode="json")
    structured = {
        "server": presented,
        "available_workloads": list_capability_catalog(),
    }
    mode = "reset to agent-reported" if req.reset_to_agent else "updated"
    caps_text = ", ".join(presented.get("capabilities") or []) or "(none)"
    return structured, f"Capabilities {mode} on server #{server.id} ({server.name}): {caps_text}"


def _serialize_endpoint(db: Session, endpoint: InferenceEndpoint) -> dict[str, Any]:
    open_requests = (
        db.query(EndpointRequest)
        .filter(
            EndpointRequest.endpoint_id == endpoint.id,
            EndpointRequest.status.in_(list(REQUEST_OPEN)),
        )
        .count()
    )
    return {
        "id": endpoint.id,
        "name": endpoint.name,
        "user_id": endpoint.user_id,
        "project_id": endpoint.project_id,
        "params": endpoint.params,
        "min_replicas": endpoint.min_replicas,
        "max_replicas": endpoint.max_replicas,
        "target_backlog": endpoint.target_backlog,
        "idle_seconds": endpoint.idle_seconds,
        "replicas": [job.id for job in endpoints_service.active_replicas(endpoint)],
        "open_requests": open_requests,
        "revisions": [
            {
                "id": rev.id,
                "revision_number": rev.revision_number,
                "runtime_id": rev.runtime_id,
                "traffic_weight": rev.traffic_weight,
                "state": rev.state,
                "replicas": [job.id for job in endpoints_service.active_replicas(endpoint, revision_id=rev.id)],
            }
            for rev in endpoint.revisions
        ],
        "created_at": endpoint.created_at.isoformat() if endpoint.created_at else None,
    }


def _resolve_readable_endpoint(db: Session, principal: Principal, ref: str) -> InferenceEndpoint:
    key = ref.strip()
    if not key:
        raise InvalidInputError("Missing required argument 'endpoint_id'")
    by_id = db.get(InferenceEndpoint, key)
    if by_id is not None:
        if not can_read(db, principal, by_id, ENDPOINTS):
            raise AccessDeniedError("Not enough permissions for this inference endpoint")
        return by_id
    found = (
        visible(db, principal, ENDPOINTS)
        .filter(InferenceEndpoint.name == key)
        .order_by(InferenceEndpoint.created_at.desc())
        .first()
    )
    if found is None:
        raise NotFoundError(f"Inference endpoint {key!r} not found")
    return found


def _handle_list_endpoints(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    project_id: int | None,
) -> tuple[dict[str, Any], str]:
    target_project = arguments.get("project_id", project_id)
    try:
        if target_project is not None:
            target_project = int(target_project)
        limit = min(max(int(arguments.get("limit", 50)), 1), 200)
    except (TypeError, ValueError):
        raise InvalidInputError("Invalid integer argument for 'project_id' or 'limit'") from None
    if target_project is not None:
        require_project_access(db, principal, target_project, write=False)
    rows = (
        visible(db, principal, ENDPOINTS, project_id=target_project)
        .order_by(InferenceEndpoint.created_at.desc())
        .limit(limit)
        .all()
    )
    items = [_serialize_endpoint(db, row) for row in rows]
    return {"items": items, "count": len(items)}, f"Found {len(items)} inference endpoint(s)"


def _handle_create_endpoint(
    db: Session,
    principal: Principal,
    storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    project_id: int | None,
) -> tuple[dict[str, Any], str]:
    name = str(arguments.get("name") or "").strip()
    params = arguments.get("params")
    if not name or not isinstance(params, dict):
        raise InvalidInputError("Required arguments: 'name' (string) and 'params' (object)")
    target_project = arguments.get("project_id", project_id)
    try:
        if target_project is not None:
            target_project = int(target_project)
        min_replicas = int(arguments.get("min_replicas", 0))
        max_replicas = int(arguments.get("max_replicas", 4))
        target_backlog = int(arguments.get("target_backlog", 4))
        idle_seconds = int(arguments.get("idle_seconds", 300))
    except (TypeError, ValueError):
        raise InvalidInputError("Invalid numeric scaling argument") from None
    if min_replicas < 0 or max_replicas < 1 or min_replicas > max_replicas:
        raise InvalidInputError("Scaling requires 0 <= min_replicas <= max_replicas and max_replicas >= 1")
    if target_project is not None:
        require_project_access(db, principal, target_project, write=True)
    owner = db.get(User, principal.user_id) if principal.user_id is not None else None
    if owner is None:
        raise AccessDeniedError("User account required to create an inference endpoint")
    try:
        endpoint = endpoints_service.create_endpoint(
            db,
            storage,
            owner,
            name,
            params,
            project_id=target_project,
            min_replicas=min_replicas,
            max_replicas=max_replicas,
            target_backlog=target_backlog,
            idle_seconds=idle_seconds,
        )
    except WorkloadError as exc:
        db.rollback()
        raise InvalidInputError(str(exc)) from None
    db.commit()
    serialized = _serialize_endpoint(db, endpoint)
    return {"endpoint": serialized}, f"Created inference endpoint {endpoint.name} ({endpoint.id})"


def _handle_invoke_endpoint(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    _project_id: int | None,
) -> tuple[dict[str, Any], str]:
    endpoint_ref = str(arguments.get("endpoint_id") or arguments.get("model") or "").strip()
    payload = arguments.get("input")
    if not isinstance(payload, dict):
        raise InvalidInputError("Missing required object argument 'input'")
    try:
        wait_seconds = float(arguments.get("wait_seconds", 30.0))
    except (TypeError, ValueError):
        raise InvalidInputError("Invalid numeric argument 'wait_seconds'") from None
    routing_key = str(arguments["routing_key"]) if arguments.get("routing_key") else None

    endpoint = _resolve_readable_endpoint(db, principal, endpoint_ref)
    req = endpoints_service.submit_request(db, endpoint, payload, utcnow(), routing_key=routing_key)
    db.commit()
    request_id = req.id

    max_wait = min(max(wait_seconds, 0.0), float(get_settings().endpoint_max_wait_seconds))
    deadline = time.monotonic() + max_wait
    while True:
        db.expire_all()
        row = db.get(EndpointRequest, request_id)
        if row is None or row.status not in REQUEST_OPEN or time.monotonic() >= deadline:
            break
        db.rollback()
        time.sleep(0.05)

    structured = {
        "id": row.id,
        "endpoint_id": endpoint.id,
        "revision_id": row.revision_id,
        "status": row.status.value,
        "output": row.output,
        "error": row.error,
    }
    return structured, f"Inference request {row.id} on endpoint {endpoint.name}: {row.status.value}"


def _handle_delete_endpoint(
    db: Session,
    principal: Principal,
    _storage: Storage,
    _hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    _project_id: int | None,
) -> tuple[dict[str, Any], str]:
    endpoint_id = str(arguments.get("endpoint_id") or "").strip()
    if not endpoint_id:
        raise InvalidInputError("Missing required argument 'endpoint_id'")
    endpoint = db.get(InferenceEndpoint, endpoint_id)
    if endpoint is None:
        raise NotFoundError(f"Inference endpoint {endpoint_id!r} not found")
    if not can_edit(principal, endpoint, db=db):
        raise AccessDeniedError("Not enough permissions to delete this inference endpoint")
    name = endpoint.name
    endpoints_service.delete_endpoint(db, endpoint, utcnow())
    db.commit()
    return {"deleted": True, "endpoint_id": endpoint_id}, f"Deleted inference endpoint {name} ({endpoint_id})"


def _wrap_ops_handler(fn, label: str):
    def _wrapped(
        db: Session,
        principal: Principal,
        storage: Storage,
        hf_client: HuggingFaceClient,
        arguments: dict[str, Any],
        project_id: int | None,
    ) -> tuple[dict[str, Any], str]:
        data = fn(db, principal, storage, hf_client, arguments, project_id)
        return data, label

    return _wrapped


def _build_ops_tools() -> tuple[CoreMcpTool, ...]:
    from xgpu.mcp import ops_tools as ops

    specs: list[tuple[str, str, tuple[str, ...], bool, dict[str, Any], Any]] = [
        ("jobs.list_jobs", "List recent GPU jobs visible to the caller.", ("jobs:read",), False,
         {"type": "object", "properties": {"status": {"type": "string"}, "limit": {"type": "integer", "default": 30}}},
         ops.handle_list_jobs),
        ("jobs.get_job", "Inspect a job's status, tasks, progress, result, and errors.", ("jobs:read",), False,
         {"type": "object", "required": ["job_id"], "properties": {"job_id": {"type": "string"}}},
         ops.handle_get_job),
        ("jobs.submit_job", "Submit a GPU workload job (blender-render, lora-finetune, model-quantize, image-generation, pytorch-ddp, photogrammetry, etc.).", ("jobs:submit",), True,
         {"type": "object", "required": ["workload_type"], "properties": {"workload_type": {"type": "string"}, "params": {"type": "object"}, "priority": {"type": "integer", "default": 0}, "placement": {"type": "object"}, "project_id": {"type": "integer"}}},
         ops.handle_submit_job),
        ("jobs.cancel_job", "Cancel a running or queued GPU job.", ("jobs:cancel",), True,
         {"type": "object", "required": ["job_id"], "properties": {"job_id": {"type": "string"}}},
         ops.handle_cancel_job),
        ("pipelines.list_pipelines", "List multi-step linear and DAG pipelines.", ("jobs:read",), False,
         {"type": "object", "properties": {"limit": {"type": "integer", "default": 20}}},
         ops.handle_list_pipelines),
        ("pipelines.submit_pipeline", "Submit a multi-step linear or DAG pipeline (e.g. blender-render -> video-encode, lora-finetune -> model-quantize).", ("jobs:submit",), True,
         {"type": "object", "required": ["steps"], "properties": {"name": {"type": "string"}, "steps": {"type": "array", "items": {"type": "object"}}, "priority": {"type": "integer", "default": 0}, "project_id": {"type": "integer"}}},
         ops.handle_submit_pipeline),
        ("pipelines.cancel_pipeline", "Cancel an active pipeline and its running steps.", ("jobs:cancel",), True,
         {"type": "object", "required": ["pipeline_id"], "properties": {"pipeline_id": {"type": "string"}}},
         ops.handle_cancel_pipeline),
        ("storage.get_stats", "Get per-section storage usage, MinIO disk capacity, quota status, >85% alerts, and reclaimable bytes.", ("models:read",), False,
         {"type": "object", "properties": {"project_id": {"type": "integer"}}},
         ops.handle_storage_stats),
        ("storage.preview_cleanup", "Dry-run preview of stale/unreferenced storage objects eligible for cleanup.", ("models:write",), False,
         {"type": "object", "properties": {"min_age_hours": {"type": "number", "default": 24}, "include_failed_jobs": {"type": "boolean", "default": True}}},
         ops.handle_preview_storage_cleanup),
        ("storage.run_cleanup", "Delete stale/unreferenced artifacts from object storage (supports dry_run).", ("models:write",), True,
         {"type": "object", "properties": {"min_age_hours": {"type": "number", "default": 24}, "include_failed_jobs": {"type": "boolean", "default": True}, "categories": {"type": "array", "items": {"type": "string"}}, "dry_run": {"type": "boolean", "default": False}}},
         ops.handle_run_storage_cleanup),
        ("compute.list_pools", "List compute pools, regions, policies, and member node IDs.", ("pools:read",), False,
         {"type": "object", "properties": {}},
         ops.handle_list_pools),
        ("experiments.list_experiments", "List experiment tracking workspaces and run counts.", ("jobs:read",), False,
         {"type": "object", "properties": {"limit": {"type": "integer", "default": 30}}},
         ops.handle_list_experiments),
        ("endpoints.list_keys", "List scoped OpenAI-compatible API keys for an inference endpoint.", ("endpoints:manage",), False,
         {"type": "object", "required": ["endpoint_id"], "properties": {"endpoint_id": {"type": "string"}}},
         ops.handle_list_endpoint_keys),
        ("endpoints.create_key", "Create a scoped xgpu_ep_... API key for an inference endpoint (OpenAI clients).", ("endpoints:manage",), True,
         {"type": "object", "required": ["endpoint_id", "name"], "properties": {"endpoint_id": {"type": "string"}, "name": {"type": "string"}, "rpm_limit": {"type": "integer"}}},
         ops.handle_create_endpoint_key),
        ("endpoints.revoke_key", "Revoke a scoped endpoint API key immediately.", ("endpoints:manage",), True,
         {"type": "object", "required": ["endpoint_id", "key_id"], "properties": {"endpoint_id": {"type": "string"}, "key_id": {"type": "string"}}},
         ops.handle_revoke_endpoint_key),
        ("endpoints.optimize_plan", "Auto-Optimizer & GPU Profiler: compute optimal runtime, quantization, KV-cache, sharding & draft model for an AI model.", ("models:read",), False,
         {"type": "object", "required": ["ai_model_id"], "properties": {"ai_model_id": {"type": "integer"}, "pool_id": {"type": "integer"}, "target_context_length": {"type": "integer", "default": 4096}, "prefer_throughput": {"type": "boolean", "default": True}}},
         ops.handle_optimize_endpoint_plan),
        ("experiments.run_eval_arena", "Run an Eval Arena (LLM-as-a-Judge + deterministic checks) comparing 2..6 endpoints and auto-logging into Experiments.", ("inference:invoke",), True,
         {"type": "object", "required": ["candidate_endpoint_ids"], "properties": {"name": {"type": "string"}, "candidate_endpoint_ids": {"type": "array", "items": {"type": "string"}}, "prompts": {"type": "array"}, "dataset_id": {"type": "integer"}, "judge_endpoint_id": {"type": "string"}, "rubric": {"type": "string", "default": "general"}, "project_id": {"type": "integer"}}},
         ops.handle_run_eval_arena),
    ]
    return tuple(
        CoreMcpTool(
            name=name,
            description=desc,
            required_scopes=scopes,
            mode="sync",
            mutating=mutating,
            input_schema=schema,
            handler=_wrap_ops_handler(fn, f"Executed {name}"),
        )
        for name, desc, scopes, mutating, schema, fn in specs
    )


CORE_MCP_TOOLS: tuple[CoreMcpTool, ...] = (
    CoreMcpTool(
        name="catalog.search_huggingface_models",
        description="Search Hugging Face Hub models by keyword and optional pipeline task before pulling.",
        required_scopes=("models:read",),
        mode="sync",
        mutating=False,
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword or owner/model fragment (e.g. 'Qwen2.5-0.5B')"},
                "task": {
                    "type": "string",
                    "description": "Optional pipeline_tag filter (e.g. 'text-generation', 'text-to-image')",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 12},
                "hf_token": {"type": "string", "description": "Optional token to include private repos (never stored)"},
            },
        },
        handler=_handle_search_huggingface,
    ),
    CoreMcpTool(
        name="catalog.pull_huggingface_model",
        description=(
            "Create an AI model in the xGPU catalog and pull a Hugging Face Hub repository directly "
            "into object storage so offline GPU workloads can use it."
        ),
        required_scopes=("models:write",),
        mode="async",
        mutating=True,
        input_schema={
            "type": "object",
            "required": ["repo_id"],
            "properties": {
                "repo_id": {
                    "type": "string",
                    "description": "Hugging Face repo ID, e.g. 'Qwen/Qwen2.5-0.5B-Instruct' or 'sshleifer/tiny-gpt2'",
                },
                "name": {"type": "string", "description": "Optional display name in the AI Models catalog"},
                "revision": {"type": "string", "default": "main", "description": "Branch, tag, or commit SHA"},
                "is_public": {"type": "boolean", "default": False},
                "project_id": {"type": "integer"},
                "allow_patterns": {"type": "array", "items": {"type": "string"}},
                "ignore_patterns": {"type": "array", "items": {"type": "string"}},
                "hf_token": {
                    "type": "string",
                    "description": "Optional Hugging Face token for gated/private models (never stored or logged)",
                },
                "background": {
                    "type": "boolean",
                    "default": True,
                    "description": "Stream files asynchronously and return poll_url (set false for small test models)",
                },
            },
        },
        handler=_handle_pull_huggingface,
    ),
    CoreMcpTool(
        name="catalog.get_huggingface_pull",
        description="Check the status and download progress of a Hugging Face model pull by pull_id.",
        required_scopes=("models:read",),
        mode="sync",
        mutating=False,
        input_schema={
            "type": "object",
            "required": ["pull_id"],
            "properties": {"pull_id": {"type": "string", "description": "Pull UUID returned by pull_huggingface_model"}},
        },
        handler=_handle_get_huggingface_pull,
    ),
    CoreMcpTool(
        name="catalog.list_ai_models",
        description="List AI models visible to the caller in the xGPU catalog (with IDs for GPU workloads).",
        required_scopes=("models:read",),
        mode="sync",
        mutating=False,
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
            },
        },
        handler=_handle_list_ai_models,
    ),
    CoreMcpTool(
        name="compute.list_servers",
        description="List compute nodes (GPU workers) visible to the caller with live status, GPUs, capabilities, and agent version.",
        required_scopes=("servers:read",),
        mode="sync",
        mutating=False,
        input_schema={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
            },
        },
        handler=_handle_list_servers,
    ),
    CoreMcpTool(
        name="compute.update_server_capabilities",
        description=(
            "Update, add, remove, or reset workload capabilities on a GPU compute node (e.g. "
            "batch-inference, inference-server, image-generation, lora-finetune, pytorch-ddp, diloco, "
            "blender-render, blender-synthetic, video-encode). Takes effect immediately in the scheduler "
            "and persists across agent restarts until reset_to_agent=true."
        ),
        required_scopes=("servers:write",),
        mode="sync",
        mutating=True,
        input_schema={
            "type": "object",
            "required": ["server_id"],
            "properties": {
                "server_id": {"type": "integer", "description": "Target compute node ID"},
                "capabilities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Full replacement list of workload capability names",
                },
                "add": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Capabilities to add to the node's current list",
                },
                "remove": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Capabilities to remove from the node's current list",
                },
                "reset_to_agent": {
                    "type": "boolean",
                    "default": False,
                    "description": "Clear manual override and revert to agent-reported capabilities",
                },
            },
        },
        handler=_handle_update_server_capabilities,
    ),
    CoreMcpTool(
        name="compute.provision_server",
        description=(
            "Command a GPU node's agent to pre-install a managed Python AI runtime (uv + torch + packages), "
            "install official native host tools (blender, ffmpeg) on Windows/Linux (or pull their Docker images), "
            "pull a workload Docker image, or verify native host tools ahead of distributed jobs."
        ),
        required_scopes=("servers:write",),
        mode="async",
        mutating=True,
        input_schema={
            "type": "object",
            "required": ["server_id"],
            "properties": {
                "server_id": {"type": "integer", "description": "Target compute node ID"},
                "kind": {
                    "type": "string",
                    "enum": ["python_runtime", "install_tools", "docker_image", "verify_tools"],
                    "default": "python_runtime",
                },
                "preset": {"type": "string", "enum": ["ai-default", "custom"], "default": "ai-default"},
                "python_version": {"type": "string"},
                "torch_version": {"type": "string"},
                "packages": {"type": "array", "items": {"type": "string"}},
                "image": {"type": "string"},
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names to verify or install (for install_tools: blender, ffmpeg)",
                },
            },
        },
        handler=_handle_provision_server,
    ),
    CoreMcpTool(
        name="compute.get_server_provision",
        description="Check the status, logs, and result of a node runtime provisioning directive.",
        required_scopes=("servers:read",),
        mode="sync",
        mutating=False,
        input_schema={
            "type": "object",
            "required": ["provision_id"],
            "properties": {"provision_id": {"type": "string"}},
        },
        handler=_handle_get_server_provision,
    ),
    CoreMcpTool(
        name="endpoints.list_endpoints",
        description="List live inference endpoints visible to the caller with active replicas and revisions.",
        required_scopes=("inference:invoke",),
        mode="sync",
        mutating=False,
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
            },
        },
        handler=_handle_list_endpoints,
    ),
    CoreMcpTool(
        name="endpoints.create_endpoint",
        description="Create a live inference-server endpoint backed by an AI model in the xGPU catalog.",
        required_scopes=("endpoints:manage",),
        mode="sync",
        mutating=True,
        input_schema={
            "type": "object",
            "required": ["name", "params"],
            "properties": {
                "name": {"type": "string", "description": "Endpoint name (also usable as OpenAI model name)"},
                "params": {
                    "type": "object",
                    "description": "inference-server params: ai_model_id, task, device, runtime, min_gpu_memory_mb",
                },
                "min_replicas": {"type": "integer", "minimum": 0, "maximum": 32, "default": 0},
                "max_replicas": {"type": "integer", "minimum": 1, "maximum": 32, "default": 4},
                "target_backlog": {"type": "integer", "minimum": 1, "maximum": 100, "default": 4},
                "idle_seconds": {"type": "integer", "minimum": 10, "maximum": 86400, "default": 300},
                "project_id": {"type": "integer"},
            },
        },
        handler=_handle_create_endpoint,
    ),
    CoreMcpTool(
        name="endpoints.invoke_endpoint",
        description="Send an inference request to a live endpoint (by endpoint_id or name) and wait for the GPU answer.",
        required_scopes=("inference:invoke",),
        mode="sync",
        mutating=True,
        input_schema={
            "type": "object",
            "required": ["endpoint_id", "input"],
            "properties": {
                "endpoint_id": {"type": "string", "description": "Endpoint UUID or endpoint name"},
                "input": {"type": "object", "description": "Model input payload (e.g. {'prompt': '...', 'max_new_tokens': 64})"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 120, "default": 30},
                "routing_key": {"type": "string"},
            },
        },
        handler=_handle_invoke_endpoint,
    ),
    CoreMcpTool(
        name="endpoints.delete_endpoint",
        description="Stop all replicas and delete an inference endpoint.",
        required_scopes=("endpoints:manage",),
        mode="sync",
        mutating=True,
        input_schema={
            "type": "object",
            "required": ["endpoint_id"],
            "properties": {"endpoint_id": {"type": "string", "description": "Endpoint UUID"}},
        },
        handler=_handle_delete_endpoint,
    ),
    *_build_ops_tools(),
)

_CORE_TOOLS_BY_NAME: dict[str, CoreMcpTool] = {tool.name: tool for tool in CORE_MCP_TOOLS}


def list_authorized_core_tools(principal: Principal) -> list[dict[str, Any]]:
    """Return built-in Core MCP tools filtered by the caller's scopes."""
    tools: list[dict[str, Any]] = []
    for tool in CORE_MCP_TOOLS:
        if not all(principal.has_scope(scope) for scope in tool.required_scopes):
            continue
        tools.append(
            {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
                "annotations": {
                    "plugin_id": "xgpu-core",
                    "mode": tool.mode,
                    "mutating": tool.mutating,
                    "approval_required": False,
                    "idempotent": not tool.mutating,
                    "required_scopes": list(tool.required_scopes),
                },
            }
        )
    return tools


def get_core_tool(name: str) -> CoreMcpTool | None:
    return _CORE_TOOLS_BY_NAME.get(name)


def invoke_core_tool(
    tool: CoreMcpTool,
    db: Session,
    principal: Principal,
    storage: Storage,
    hf_client: HuggingFaceClient,
    arguments: dict[str, Any],
    *,
    project_id: int | None = None,
) -> dict[str, Any]:
    """Re-verify caller scopes and execute a built-in Core MCP tool."""
    missing = [scope for scope in tool.required_scopes if not principal.has_scope(scope)]
    if missing:
        raise AccessDeniedError(f"Missing required scope(s): {', '.join(missing)}")
    structured, summary = tool.handler(db, principal, storage, hf_client, arguments, project_id)
    is_error = bool(
        structured.get("pull", {}).get("status") == "FAILED"
        or structured.get("provision", {}).get("status") == "FAILED"
        or structured.get("status") == "FAILED"
    )
    return {
        "isError": is_error,
        "structuredContent": structured,
        "content": [{"type": "text", "text": summary}],
    }
