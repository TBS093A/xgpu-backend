"""Versioned Core Inventory Import API for external infra plugins such as xgpu-infra (INF01, ADR A05/A07).

Plugins NEVER write directly to Core PostgreSQL tables. Instead, ``xgpu-infra`` imports/syncs
discovered local VMs and bare-metal hosts through ``POST /compute/v1/import-host`` using external
provenance keys ``(external_plugin_id, external_uid)``:
- Idempotent upsert: re-syncing the same host updates freshness/hardware without creating duplicates.
- ``observe-only`` mode never installs an agent, never issues a new agent token on re-sync, and
  defaults to ``CORDONED`` unless explicitly promoted to ``execution`` or ``managed``.
- Offline never destroys the machine row.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from xgpu.audit.service import record_audit
from xgpu.auth.deps import require_principal
from xgpu.auth.principal import Principal
from xgpu.compute.lifecycle import NodeLifecycleState
from xgpu.compute.models import ComputePool, Server, ServerStatus, ServerType, WorkerType
from xgpu.compute.schemas import ServerResponseSchema
from xgpu.db import get_db
from xgpu.events.outbox import emit, server_topic
from xgpu.plugins.contract import DataOwner, PluginManifest
from xgpu.plugins.models import PluginInstallation, PluginState
from xgpu.tenancy.service import require_project_access

router = APIRouter(prefix="/compute/v1", tags=["compute-import"])

# The data-ownership rule a plugin must declare to import hosts into Core (ADR A05).
_IMPORTED_RESOURCE = "machines"


def require_import_provenance(db: Session, principal: Principal, plugin_id: str) -> None:
    """Bind ``external_plugin_id`` to the caller: provenance is a claim, so it must be authorized.

    The plugin must be installed and ENABLED, declare in its manifest that it owns ``machines`` and
    syncs them through the Core API, and the credential must hold ``<tool_namespace>:import`` (e.g.
    ``infra:import``), a scope granted on purpose to that plugin's service account. A credential with
    only ``servers:write`` can therefore not import, or overwrite hosts, in another plugin's name.
    """
    row = db.query(PluginInstallation).filter(PluginInstallation.plugin_id == plugin_id).first()
    if row is None or row.state != PluginState.ENABLED:
        raise HTTPException(status_code=403, detail=f"{plugin_id!r} is not an enabled plugin")
    manifest = PluginManifest.model_validate(row.manifest)
    owns_machines = any(
        rule.resource == _IMPORTED_RESOURCE and rule.owner == DataOwner.PLUGIN_DB and rule.sync_via == "core_api"
        for rule in manifest.data_ownership
    )
    if not owns_machines:
        raise HTTPException(
            status_code=403,
            detail=f"Plugin {plugin_id!r} does not declare ownership of {_IMPORTED_RESOURCE!r} synced via core_api",
        )
    principal.require_scope(f"{manifest.tool_namespace}:import")


def require_imported_host_owner(db: Session, principal: Principal, server: Server, requested_project_id: int | None) -> None:
    """A re-import may only refresh a host the caller could write anyway, and never moves it.

    The upsert key ``(external_plugin_id, external_uid)`` is global, so without this a caller with
    access to one project could rename, re-mode or re-cordon a host of another project.
    """
    if requested_project_id is not None and requested_project_id != server.project_id:
        raise HTTPException(status_code=409, detail="This host is already imported into another project")
    if server.project_id is not None:
        try:
            require_project_access(db, principal, server.project_id, write=True)
        except HTTPException as exc:
            raise HTTPException(status_code=409, detail="This host is already imported by another owner") from exc
        return
    # a personal (project-less) host: its owner or an admin
    if principal.project_id is not None or not (principal.is_admin or principal.user_id == server.user_id):
        raise HTTPException(status_code=409, detail="This host is already imported by another owner")


def _audited_state(server: Server) -> dict[str, Any]:
    """The fields of an imported host whose change is worth an audit record."""
    lifecycle = server.lifecycle_state
    return {
        "name": server.name,
        "management_mode": server.management_mode,
        "status": server.status.value if server.status is not None else None,
        "lifecycle_state": lifecycle.value if hasattr(lifecycle, "value") else lifecycle,
    }


def _naive_utc(value: datetime) -> datetime:
    """Core stores naive UTC timestamps; plugins send ISO-8601 with an offset."""
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo is not None else value


class ExternalHostImportSchema(BaseModel):
    external_plugin_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z][a-z0-9-]{1,47}$")
    external_uid: str = Field(min_length=1, max_length=128)
    external_resource_version: str = Field(default="1", min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=200)
    site: str = Field(default="local-lab", min_length=1, max_length=128)
    region: str | None = Field(default=None, max_length=64)
    description: str = Field(default="Imported by xgpu-infra", max_length=500)
    management_mode: Literal["observe-only", "execution", "managed"] = "observe-only"
    server_type: ServerType = ServerType.AI
    worker_type: WorkerType | None = WorkerType.SLAVE
    project_id: int | None = None
    pool_id: int | None = None
    is_shared: bool = False
    tasks_limit: int = Field(default=1, ge=1, le=256)
    gpu: list[dict[str, Any]] | None = None
    cpu: dict[str, Any] | None = None
    ram: str = "0"
    labels: dict[str, str] | None = None
    capabilities: list[str] | None = None
    address: str | None = Field(default=None, max_length=255)
    online: bool | None = None
    observed_at: datetime | None = None


class ExternalHostImportResponse(BaseModel):
    created: bool
    server: ServerResponseSchema
    agent_token: str | None = None  # ONLY returned when creating a non-observe-only host


@router.post("/import-host", response_model=ExternalHostImportResponse)
def import_external_host(
    data: ExternalHostImportSchema,
    principal: Principal = Depends(require_principal("servers:write")),
    db: Session = Depends(get_db),
):
    """Idempotently import or refresh a VM / bare-metal host owned by an external infra plugin (INF01)."""
    now = datetime.utcnow()
    observed_at = _naive_utc(data.observed_at) if data.observed_at else now
    require_import_provenance(db, principal, data.external_plugin_id)
    target_project_id = data.project_id if data.project_id is not None else principal.project_id

    if data.pool_id is not None and db.get(ComputePool, data.pool_id) is None:
        raise HTTPException(status_code=404, detail="Compute pool not found")

    existing = (
        db.query(Server)
        .filter(
            Server.external_plugin_id == data.external_plugin_id,
            Server.external_uid == data.external_uid,
        )
        .with_for_update()
        .first()
    )
    if existing is None:
        if target_project_id is not None:
            require_project_access(db, principal, target_project_id, write=True)
    else:
        require_imported_host_owner(db, principal, existing, target_project_id)

    owner_user_id = principal.user_id
    if existing is None:
        # observe-only hosts stay CORDONED (visible for inventory/telemetry, never executing jobs)
        initial_lifecycle = (
            NodeLifecycleState.CORDONED
            if data.management_mode == "observe-only"
            else NodeLifecycleState.SCHEDULABLE
        )
        initial_status = ServerStatus.ONLINE if data.online else ServerStatus.OFFLINE
        server = Server(
            user_id=owner_user_id,
            project_id=target_project_id,
            name=data.name,
            description=data.description,
            type=data.server_type,
            worker_type=data.worker_type if data.server_type == ServerType.AI else None,
            status=initial_status,
            lifecycle_state=initial_lifecycle,
            lifecycle_reason=(
                "observe-only import (non-schedulable)" if data.management_mode == "observe-only" else None
            ),
            lifecycle_updated_at=now,
            is_shared=data.is_shared,
            tasks_limit=data.tasks_limit,
            site=data.site,
            region=data.region,
            pool_id=data.pool_id,
            gpu=data.gpu,
            cpu=data.cpu,
            ram=data.ram,
            labels=data.labels,
            capabilities=data.capabilities,
            address=data.address,
            external_plugin_id=data.external_plugin_id,
            external_uid=data.external_uid,
            external_resource_version=data.external_resource_version,
            management_mode=data.management_mode,
            last_observed_at=observed_at,
        )
        token = server.issue_token()
        db.add(server)
        db.flush()
        emit(
            db,
            server_topic(server.id),
            "server.imported",
            server_id=server.id,
            external_plugin_id=data.external_plugin_id,
            external_uid=data.external_uid,
            management_mode=data.management_mode,
        )
        record_audit(
            db,
            actor=(principal.kind.value, str(principal.actor_id)),
            action="server.imported",
            resource_type="server",
            resource_id=server.id,
            project_id=target_project_id,
            after={
                "external_plugin_id": data.external_plugin_id,
                "external_uid": data.external_uid,
                "management_mode": data.management_mode,
                "site": data.site,
            },
            now=now,
        )
        db.commit()
        db.refresh(server)
        return ExternalHostImportResponse(
            created=True,
            server=ServerResponseSchema.model_validate(server),
            agent_token=None if data.management_mode == "observe-only" else token,
        )

    # Idempotent update of existing imported machine (offline never destroys the row!)
    before = _audited_state(existing)
    existing.name = data.name
    existing.site = data.site
    if data.region is not None:
        existing.region = data.region
    if data.pool_id is not None:
        existing.pool_id = data.pool_id
    if data.gpu is not None:
        existing.gpu = data.gpu
    if data.cpu is not None:
        existing.cpu = data.cpu
    if data.ram and data.ram != "0":  # "0" is the schema default, i.e. not reported
        existing.ram = data.ram
    if data.labels is not None:
        existing.labels = data.labels
    if data.capabilities is not None:
        existing.capabilities = data.capabilities
    if data.address is not None:
        existing.address = data.address
    if data.online is not None:
        existing.status = ServerStatus.ONLINE if data.online else ServerStatus.OFFLINE
    existing.external_resource_version = data.external_resource_version
    existing.management_mode = data.management_mode
    existing.last_observed_at = observed_at
    if data.management_mode == "observe-only" and existing.lifecycle_state == NodeLifecycleState.SCHEDULABLE:
        existing.lifecycle_state = NodeLifecycleState.CORDONED
        existing.lifecycle_reason = "observe-only import (non-schedulable)"
        existing.lifecycle_updated_at = now
    after = _audited_state(existing)
    emit(
        db,
        server_topic(existing.id),
        "server.import_refreshed",
        server_id=existing.id,
        external_plugin_id=data.external_plugin_id,
        external_uid=data.external_uid,
        management_mode=data.management_mode,
        external_resource_version=data.external_resource_version,
    )
    if after != before:
        # a periodic re-sync only refreshes freshness and hardware; what changes who may run work
        # on the host (mode, status, lifecycle, name) is audited
        record_audit(
            db,
            actor=(principal.kind.value, str(principal.actor_id)),
            action="server.import_updated",
            resource_type="server",
            resource_id=existing.id,
            project_id=existing.project_id,
            before=before,
            after=after,
            now=now,
        )
    db.commit()
    db.refresh(existing)
    return ExternalHostImportResponse(
        created=False,
        server=ServerResponseSchema.model_validate(existing),
        agent_token=None,
    )
