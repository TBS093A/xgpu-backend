"""Remote node runtime/image/tool provisioning service (hexagonal domain service).

Allows authorized users and MCP agents to command a compute node's agent (via heartbeat directives)
to pre-install managed Python environments (uv + torch + pip packages), pre-pull workload container
images, or verify native tools ahead of distributed jobs — with strict structured validation and
zero raw shell execution.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from xgpu.audit.service import record_audit
from xgpu.auth.principal import Principal
from xgpu.authz.policy import SERVERS, can_edit, can_read
from xgpu.compute.capabilities import merge_provisioned_capabilities
from xgpu.compute.models import Server, ServerProvision
from xgpu.config import get_settings
from xgpu.errors import AccessDeniedError, InvalidInputError, NotFoundError
from xgpu.events.outbox import emit, server_topic
from xgpu.workloads.python_runtime import AI_WORKLOAD_CAPABILITIES, TORCH_VERSION, python_choices, python_runtime

_PACKAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-\[\]<>!=~,@/]{0,199}$")
_TOOL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,299}$")
_VERSION_RE = re.compile(r"^(?:latest|v?[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9._-]+)?)$")
_TERMINAL_STATUSES = frozenset({"SUCCEEDED", "FAILED"})
_MAX_LOG_LINES = 200

INSTALLABLE_TOOLS: frozenset[str] = frozenset({"blender", "ffmpeg", "llama-cpp", "colmap"})
TOOL_WORKLOAD_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "blender": ("blender-render", "blender-synthetic"),
    "ffmpeg": ("video-encode",),
    "llama-cpp": ("inference-server", "model-quantize"),
    "colmap": ("photogrammetry",),
}


def _validate_packages(packages: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in packages:
        pkg = raw.strip()
        if not pkg:
            continue
        if pkg.startswith("-") or not _PACKAGE_RE.match(pkg):
            raise InvalidInputError(f"Invalid package specifier {raw!r}; flags and shell characters are forbidden")
        if pkg not in seen:
            seen.add(pkg)
            cleaned.append(pkg)
    return cleaned


def _validate_tools(tools: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tools:
        tool = raw.strip()
        if not tool:
            continue
        if not _TOOL_RE.match(tool):
            raise InvalidInputError(f"Invalid tool name {raw!r}")
        if tool not in seen:
            seen.add(tool)
            cleaned.append(tool)
    if not cleaned:
        raise InvalidInputError("verify_tools requires at least one tool name")
    return cleaned


def _validate_install_tools(tools: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tools:
        tool = raw.strip().lower()
        if not tool:
            continue
        if tool not in INSTALLABLE_TOOLS:
            allowed = ", ".join(sorted(INSTALLABLE_TOOLS))
            raise InvalidInputError(f"Tool {raw!r} cannot be installed remotely; allowed tools: {allowed}")
        if tool not in seen:
            seen.add(tool)
            cleaned.append(tool)
    if not cleaned:
        allowed = ", ".join(sorted(INSTALLABLE_TOOLS))
        raise InvalidInputError(f"install_tools requires at least one tool name ({allowed})")
    return cleaned


def _validate_image(image: str | None) -> str:
    ref = (image or "").strip()
    if not ref or not _IMAGE_RE.match(ref):
        raise InvalidInputError("docker_image requires a valid container image reference")
    return ref


def _build_python_runtime_spec(
    *,
    preset: str | None,
    python_version: str | None,
    torch_version: str | None,
    packages: list[str],
    image: str | None,
) -> dict[str, Any]:
    allowed = python_choices()
    version = (python_version or "").strip() or allowed[0]
    if version not in allowed:
        raise InvalidInputError(f"Python {version} is not offered; choose one of: {', '.join(allowed)}")
    extra = _validate_packages(packages)
    effective_preset = preset or "ai-default"
    if effective_preset == "ai-default":
        base = python_runtime(version)
        merged = list(base["packages"]) + [pkg for pkg in extra if pkg not in base["packages"]]
        runtime_spec = {
            "version": version,
            "torch": (torch_version or "").strip() or base["torch"],
            "packages": merged,
        }
    else:
        if not extra and not torch_version:
            raise InvalidInputError("custom python_runtime requires packages or torch_version")
        runtime_spec = {
            "version": version,
            "torch": (torch_version or "").strip() or (TORCH_VERSION if torch_version else ""),
            "packages": extra,
        }
    spec: dict[str, Any] = {"preset": effective_preset, "python": runtime_spec}
    if image and image.strip():
        spec["image"] = _validate_image(image)
    elif effective_preset == "ai-default":
        spec["image"] = get_settings().inference_image
    return spec


def _validate_agent_version(version: str | None) -> str:
    val = (version or "latest").strip()
    if not _VERSION_RE.match(val):
        raise InvalidInputError(f"Invalid target agent version {version!r}; use 'latest' or semver like 'v0.19.0'")
    return val


def _build_provision_spec(
    *,
    kind: str,
    preset: str | None,
    python_version: str | None,
    torch_version: str | None,
    packages: list[str],
    image: str | None,
    tools: list[str],
    version: str | None = None,
) -> dict[str, Any]:
    if kind == "python_runtime":
        return _build_python_runtime_spec(
            preset=preset,
            python_version=python_version,
            torch_version=torch_version,
            packages=packages,
            image=image,
        )
    if kind == "docker_image":
        return {"image": _validate_image(image)}
    if kind == "verify_tools":
        return {"tools": _validate_tools(tools)}
    if kind == "install_tools":
        return {"tools": _validate_install_tools(tools)}
    if kind == "agent_upgrade":
        return {"version": _validate_agent_version(version)}
    if kind == "desktop_upgrade":
        return {"version": _validate_agent_version(version)}
    raise InvalidInputError(f"Unsupported provision kind {kind!r}")


def create_server_provision(
    db: Session,
    principal: Principal,
    server_id: int,
    *,
    kind: str = "python_runtime",
    preset: str | None = "ai-default",
    python_version: str | None = None,
    torch_version: str | None = None,
    packages: list[str] | None = None,
    image: str | None = None,
    tools: list[str] | None = None,
    version: str | None = None,
) -> ServerProvision:
    """Validate permissions & spec, persist a PENDING ServerProvision, and emit an audit event."""
    server = db.get(Server, server_id)
    if server is None:
        raise NotFoundError("Server not found")
    if not can_edit(principal, server, db=db):
        raise AccessDeniedError("Not enough permissions to provision this server")

    spec = _build_provision_spec(
        kind=kind,
        preset=preset,
        python_version=python_version,
        torch_version=torch_version,
        packages=list(packages or []),
        image=image,
        tools=list(tools or []),
        version=version,
    )
    now = datetime.now(timezone.utc)
    row = ServerProvision(
        id=str(uuid.uuid4()),
        server_id=server.id,
        user_id=principal.user_id,
        kind=kind,
        spec=spec,
        status="PENDING",
        created_at=now,
    )
    db.add(row)
    emit(db, server_topic(server.id), "server.provision_requested", server_id=server.id, provision_id=row.id, kind=kind)
    record_audit(
        db,
        actor=(principal.kind.value, principal.actor_id),
        action="server.provision.requested",
        resource_type="server",
        resource_id=server.id,
        project_id=server.project_id,
        after={"provision_id": row.id, "kind": kind, "spec": spec},
        now=now,
    )
    db.commit()
    db.refresh(row)
    return row


def list_server_provisions(db: Session, principal: Principal, server_id: int) -> list[ServerProvision]:
    server = db.get(Server, server_id)
    if server is None:
        raise NotFoundError("Server not found")
    if not can_read(db, principal, server, SERVERS):
        raise AccessDeniedError("Not enough permissions for this server")
    return (
        db.query(ServerProvision)
        .filter(ServerProvision.server_id == server.id)
        .order_by(ServerProvision.created_at.desc())
        .limit(20)
        .all()
    )


def get_server_provision(db: Session, principal: Principal, provision_id: str) -> ServerProvision:
    row = db.get(ServerProvision, provision_id)
    if row is None:
        raise NotFoundError("Server provision not found")
    server = db.get(Server, row.server_id)
    if server is None or not can_read(db, principal, server, SERVERS):
        raise AccessDeniedError("Not enough permissions for this server provision")
    return row


def pending_provisions_for_agent(db: Session, server_id: int) -> list[dict[str, Any]]:
    """Return wire-format directives for PENDING provisions on ``server_id`` (delivered in heartbeat)."""
    rows = (
        db.query(ServerProvision)
        .filter(ServerProvision.server_id == server_id, ServerProvision.status == "PENDING")
        .order_by(ServerProvision.created_at.asc())
        .limit(5)
        .all()
    )
    directives: list[dict[str, Any]] = []
    for row in rows:
        spec = row.spec or {}
        directive: dict[str, Any] = {"id": row.id, "kind": row.kind}
        if spec.get("python"):
            directive["python"] = spec["python"]
        if spec.get("image"):
            directive["image"] = spec["image"]
        if spec.get("tools"):
            directive["tools"] = spec["tools"]
        if spec.get("version"):
            directive["version"] = spec["version"]
        directives.append(directive)
    return directives


def _unlocked_capabilities_for_provision(row: ServerProvision) -> tuple[str, ...]:
    spec = row.spec or {}
    if row.kind == "python_runtime" and spec.get("preset") == "ai-default":
        return tuple(AI_WORKLOAD_CAPABILITIES)
    if row.kind == "install_tools":
        unlocked: list[str] = []
        for tool in spec.get("tools") or ():
            unlocked.extend(TOOL_WORKLOAD_CAPABILITIES.get(str(tool).lower(), ()))
        return tuple(dict.fromkeys(unlocked))
    return ()


def _apply_unlocked_capabilities(db: Session, server_id: int, row: ServerProvision) -> None:
    if row.status != "SUCCEEDED":
        return
    unlocked = _unlocked_capabilities_for_provision(row)
    if not unlocked:
        return
    server = db.get(Server, server_id)
    if server is not None:
        merged_caps = merge_provisioned_capabilities(server, unlocked)
        row.result = {**(row.result or {}), "enabled_capabilities": merged_caps}


def record_provision_event(
    db: Session,
    server_id: int,
    provision_id: str,
    *,
    status: str,
    log_lines: list[str] | None = None,
    error: str | None = None,
    result: dict[str, Any] | None = None,
) -> ServerProvision:
    """Apply an agent progress/terminal report for ``provision_id`` owned by ``server_id``."""
    row = db.get(ServerProvision, provision_id)
    if row is None or row.server_id != server_id:
        raise NotFoundError("Server provision not found")
    if row.status in _TERMINAL_STATUSES:
        return row

    now = datetime.now(timezone.utc)
    if status == "RUNNING":
        row.status = "RUNNING"
        row.started_at = row.started_at or now
    elif status in _TERMINAL_STATUSES:
        row.status = status
        row.started_at = row.started_at or now
        row.finished_at = now
    else:
        raise InvalidInputError(f"Unsupported provision status {status!r}")

    if log_lines:
        existing = row.log_tail.splitlines() if row.log_tail else []
        merged = (existing + [str(line) for line in log_lines])[-_MAX_LOG_LINES:]
        row.log_tail = "\n".join(merged)
    if error is not None:
        row.error = str(error)[:4000]
    if result is not None:
        row.result = dict(result)

    _apply_unlocked_capabilities(db, server_id, row)

    emit(
        db,
        server_topic(server_id),
        "server.provision_updated",
        server_id=server_id,
        provision_id=row.id,
        status=row.status,
    )
    db.commit()
    db.refresh(row)
    return row
