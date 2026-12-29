"""Hexagonal domain service for server workload capabilities & catalog metadata.

Separates agent-reported host capabilities (``reported_capabilities``) from operator-managed
overrides (``capabilities_override``) so edits made through the Web UI, REST API, or MCP take
effect immediately in the scheduler and survive agent restarts without being overwritten.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from xgpu.audit.service import record_audit
from xgpu.auth.principal import Principal
from xgpu.authz.policy import can_edit
from xgpu.compute.models import Server
from xgpu.errors import AccessDeniedError, InvalidInputError, NotFoundError
from xgpu.events.outbox import emit, server_topic
from xgpu.workloads.base import all_workloads

_CAPABILITY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_MAX_CAPABILITIES = 64

CAPABILITY_CATEGORIES: dict[str, str] = {
    "batch-inference": "AI",
    "inference-server": "AI",
    "image-generation": "AI",
    "lora-finetune": "AI",
    "model-quantize": "AI",
    "pytorch-ddp": "AI",
    "diloco": "AI",
    "blender-render": "RENDER",
    "blender-synthetic": "RENDER",
    "gltf-preview": "RENDER",
    "video-encode": "RENDER",
    "photogrammetry": "RENDER",
    "container-batch": "GENERAL",
    "ci-runner": "GENERAL",
}

CAPABILITY_LABELS: dict[str, str] = {
    "batch-inference": "Batch Inference",
    "inference-server": "Inference Server (Serving)",
    "image-generation": "Image Generation",
    "lora-finetune": "LoRA Fine-Tuning",
    "model-quantize": "Model Quantize (GGUF)",
    "pytorch-ddp": "PyTorch DDP Training",
    "diloco": "DiLoCo Distributed Training",
    "blender-render": "Blender Render",
    "blender-synthetic": "Blender Synthetic Data",
    "gltf-preview": "glTF Preview",
    "video-encode": "Video Encode (FFmpeg)",
    "photogrammetry": "Photogrammetry",
    "container-batch": "Container Batch",
    "ci-runner": "CI Runner",
}

_CATEGORY_ORDER = {"AI": 0, "RENDER": 1, "GENERAL": 2}


def capability_category(name: str) -> str:
    """Return the instance category ('AI', 'RENDER', or 'GENERAL') for a workload capability."""
    return CAPABILITY_CATEGORIES.get(name, "GENERAL")


def capability_label(name: str) -> str:
    """Human-readable label for a workload capability name."""
    return CAPABILITY_LABELS.get(name, name.replace("-", " ").replace("_", " ").title())


def list_capability_catalog() -> list[dict[str, Any]]:
    """Return all registered workload capabilities (including internal serving) grouped by category."""
    items = [
        {
            "name": w.name,
            "label": capability_label(w.name),
            "category": capability_category(w.name),
            "description": w.description,
            "internal": bool(getattr(w, "internal", False)),
        }
        for w in all_workloads()
    ]
    items.sort(key=lambda item: (_CATEGORY_ORDER.get(item["category"], 99), item["name"]))
    return items


def normalize_capabilities(values: Sequence[str]) -> list[str]:
    """Validate, deduplicate, and sort a sequence of workload capability names."""
    if len(values) > _MAX_CAPABILITIES:
        raise InvalidInputError(f"At most {_MAX_CAPABILITIES} capabilities are allowed per server")
    cleaned: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            raise InvalidInputError(f"Capability name must be a string, got {type(raw).__name__}")
        cap = raw.strip().lower()
        if not cap:
            continue
        if not _CAPABILITY_RE.match(cap):
            raise InvalidInputError(
                f"Invalid capability name {raw!r}: use lowercase letters, digits, '.', '_' or '-'"
            )
        cleaned.add(cap)
    return sorted(cleaned)


def apply_agent_capabilities(server: Server, reported: Sequence[str]) -> list[str]:
    """Record agent-reported capabilities without clobbering an explicit operator override."""
    normalized = normalize_capabilities(reported)
    server.reported_capabilities = normalized
    if server.capabilities_override is None:
        server.capabilities = list(normalized)
    else:
        server.capabilities = list(server.capabilities_override)
    return list(server.capabilities)


def merge_provisioned_capabilities(server: Server, extra: Sequence[str]) -> list[str]:
    """Persist capabilities unlocked by remote provisioning so agent restarts retain them."""
    merged = sorted(set(server.capabilities or ()) | set(normalize_capabilities(extra)))
    server.capabilities = merged
    server.capabilities_override = list(merged)
    return merged


def _resolve_capability_update(
    server: Server,
    *,
    capabilities: Sequence[str] | None,
    add: Sequence[str] | None,
    remove: Sequence[str] | None,
    reset_to_agent: bool,
) -> tuple[list[str], list[str] | None]:
    has_incremental = add is not None or remove is not None
    if reset_to_agent:
        if capabilities is not None or has_incremental:
            raise InvalidInputError("reset_to_agent cannot be combined with capabilities, add, or remove")
        fallback = list(server.reported_capabilities) if server.reported_capabilities is not None else []
        return fallback, None

    if capabilities is not None:
        if has_incremental:
            raise InvalidInputError("Provide either 'capabilities' or 'add'/'remove', not both")
        normalized = normalize_capabilities(capabilities)
        return normalized, list(normalized)

    if has_incremental:
        current = set(server.capabilities or ())
        if add:
            current.update(normalize_capabilities(add))
        if remove:
            current.difference_update(normalize_capabilities(remove))
        updated = sorted(current)
        return updated, list(updated)

    raise InvalidInputError("Provide 'capabilities', 'add'/'remove', or 'reset_to_agent=true'")


def update_server_capabilities(
    db: Session,
    principal: Principal,
    server_id: int,
    *,
    capabilities: Sequence[str] | None = None,
    add: Sequence[str] | None = None,
    remove: Sequence[str] | None = None,
    reset_to_agent: bool = False,
) -> Server:
    """Update or reset a node's effective workload capabilities with authorization and audit logging."""
    server = db.get(Server, server_id)
    if server is None:
        raise NotFoundError("Server not found")
    if not can_edit(principal, server, db=db):
        raise AccessDeniedError("Not enough permissions to update capabilities on this server")

    before = {
        "capabilities": list(server.capabilities or ()),
        "capabilities_override": list(server.capabilities_override) if server.capabilities_override is not None else None,
    }
    effective, override = _resolve_capability_update(
        server,
        capabilities=capabilities,
        add=add,
        remove=remove,
        reset_to_agent=reset_to_agent,
    )
    server.capabilities = effective
    server.capabilities_override = override

    now = datetime.now(timezone.utc)
    emit(
        db,
        server_topic(server.id),
        "server.capabilities_updated",
        server_id=server.id,
        capabilities=effective,
        override=override is not None,
    )
    record_audit(
        db,
        actor=(principal.kind.value, principal.actor_id),
        action="server.capabilities.updated",
        resource_type="server",
        resource_id=server.id,
        project_id=server.project_id,
        before=before,
        after={"capabilities": effective, "capabilities_override": override},
        now=now,
    )
    db.commit()
    db.refresh(server)
    return server
