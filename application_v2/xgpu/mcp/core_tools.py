"""Built-in Core MCP tools exposed alongside enabled plugin operations.

Each core tool delegates directly to the exact same hexagonal domain service as the REST API
(no duplicate business logic, same scope checks, same ``xgpu.errors`` domain exceptions).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.authz.policy import AI_MODELS, SERVERS, visible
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
from xgpu.compute.live import present_servers
from xgpu.compute.provisioning import create_server_provision, get_server_provision
from xgpu.compute.schemas import ServerProvisionCreateSchema, ServerProvisionResponseSchema
from xgpu.errors import AccessDeniedError, InvalidInputError
from xgpu.storage.base import Storage
from xgpu.tenancy.service import require_project_access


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
        name="compute.provision_server",
        description=(
            "Command a GPU node's agent to pre-install a managed Python AI runtime (uv + torch + packages), "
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
                    "enum": ["python_runtime", "docker_image", "verify_tools"],
                    "default": "python_runtime",
                },
                "preset": {"type": "string", "enum": ["ai-default", "custom"], "default": "ai-default"},
                "python_version": {"type": "string"},
                "torch_version": {"type": "string"},
                "packages": {"type": "array", "items": {"type": "string"}},
                "image": {"type": "string"},
                "tools": {"type": "array", "items": {"type": "string"}},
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
    )
    return {
        "isError": is_error,
        "structuredContent": structured,
        "content": [{"type": "text", "text": summary}],
    }
