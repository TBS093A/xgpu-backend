"""Server (compute node) management for users.

The agent-facing part (self update, heartbeat) lives in xgpu.agent.api. The agent token is shown
only in the responses that issue it (creation, rotation) and is stored as a hash.
"""

from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session, joinedload

from xgpu.audit.service import record_audit
from xgpu.auth.deps import get_current_active_user, require_principal
from xgpu.auth.principal import Principal
from xgpu.authz.guards import load_editable, load_readable, load_removable
from xgpu.authz.policy import SERVERS, visible
from xgpu.clock import utcnow
from xgpu.compute.capabilities import (
    list_capability_catalog,
    normalize_capabilities,
    update_server_capabilities,
)
from xgpu.compute.drain import drain_active_attempts
from xgpu.compute.lifecycle import LifecycleTransitionError, NodeLifecycleState, validate_lifecycle_transition
from xgpu.compute.live import present_server, present_servers
from xgpu.compute.models import ComputePool, Server, ServerStatus, ServerType, WorkerType
from xgpu.compute.network import discover_network_groups
from xgpu.compute.pools import can_manage_pool, can_use_pool
from xgpu.compute.provisioning import create_server_provision, get_server_provision, list_server_provisions
from xgpu.compute.schemas import (
    CapabilityCatalogItemSchema,
    NetworkPreferenceUpdateSchema,
    NodeDrainRequestSchema,
    NodeLifecycleReasonSchema,
    NodeQuarantineRequestSchema,
    NodeUnquarantineRequestSchema,
    ServerAvailabilityResponseSchema,
    ServerCapabilitiesUpdateSchema,
    ServerCreateSchema,
    ServerProvisionCreateSchema,
    ServerProvisionResponseSchema,
    ServerResponseSchema,
    ServerUpdateSchema,
    ServerVerificationRecordSchema,
    ServerWithTokenSchema,
)
from xgpu.db import get_db
from xgpu.events.outbox import emit, server_topic
from xgpu.identity.models import User
from xgpu.web.pagination import Page, PageParams, paginate

router = APIRouter(tags=["servers"])


def _with_token(server: Server, token: str) -> ServerWithTokenSchema:
    return ServerWithTokenSchema(**ServerResponseSchema.model_validate(server).model_dump(), token=token)


def _validate_pool_assignment(db: Session, user: User, pool_id: int | None) -> None:
    if pool_id is None:
        return
    pool = db.get(ComputePool, pool_id)
    if pool is None:
        raise HTTPException(status_code=404, detail="Compute pool not found")
    if not can_manage_pool(user, pool):
        raise HTTPException(status_code=403, detail="Not enough permissions to assign servers to this pool")



def _apply_lifecycle_transition(
    db: Session,
    server: Server,
    principal: Principal,
    target: NodeLifecycleState,
    *,
    action: str,
    reason: str | None,
    now: datetime,
    allow_unquarantine: bool = False,
    drain_deadline_at: datetime | None = None,
) -> None:
    previous = server.lifecycle_state or NodeLifecycleState.SCHEDULABLE
    try:
        validate_lifecycle_transition(previous, target, allow_unquarantine=allow_unquarantine)
    except LifecycleTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    server.lifecycle_state = target
    server.lifecycle_reason = reason
    server.lifecycle_updated_at = now
    server.drain_deadline_at = drain_deadline_at
    emit(
        db,
        server_topic(server.id),
        "server.lifecycle_changed",
        server_id=server.id,
        previous_state=previous.value,
        lifecycle_state=target.value,
        reason=reason,
    )
    record_audit(
        db,
        actor=(principal.kind.value, principal.actor_id),
        action=f"server.lifecycle.{action}",
        resource_type="server",
        resource_id=server.id,
        project_id=server.project_id,
        before={"lifecycle_state": previous.value},
        after={"lifecycle_state": target.value, "reason": reason},
        now=now,
    )


@router.post("/servers", response_model=ServerWithTokenSchema)
def create_server(
    data: ServerCreateSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    if data.type == ServerType.AI and not data.worker_type:
        raise HTTPException(status_code=400, detail="Worker type must be specified for AI servers")
    _validate_pool_assignment(db, current_user, data.pool_id)
    payload = data.model_dump(mode="json")
    raw_capabilities = payload.pop("capabilities", None)
    if raw_capabilities is not None:
        normalized_caps = normalize_capabilities(raw_capabilities)
        payload["capabilities"] = normalized_caps
        payload["capabilities_override"] = list(normalized_caps)
    server = Server(user_id=current_user.id, status=ServerStatus.OFFLINE, ram="0", site="default", **payload)
    token = server.issue_token()
    db.add(server)
    db.commit()
    db.refresh(server)
    return _with_token(server, token)


@router.post("/servers/{server_id}/token", response_model=ServerWithTokenSchema)
def rotate_server_token(
    server_id: int,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Issue a new agent token; the previous one stops working immediately."""
    server = load_editable(db, current_user, SERVERS, server_id, for_update=True)
    token = server.issue_token()
    db.commit()
    return _with_token(server, token)


@router.put("/servers/{server_id}", response_model=ServerResponseSchema)
def update_server(
    server_id: int,
    data: ServerUpdateSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    changes = data.model_dump(exclude_unset=True, mode="json")
    if not changes:
        raise HTTPException(status_code=400, detail="No fields to update")
    server = load_editable(db, current_user, SERVERS, server_id)
    if "pool_id" in changes:
        _validate_pool_assignment(db, current_user, changes["pool_id"])
    has_capabilities = "capabilities" in changes
    raw_capabilities = changes.pop("capabilities", None)
    for field, value in changes.items():
        setattr(server, field, value)
    if server.type == ServerType.AI and server.worker_type is None:
        server.worker_type = WorkerType.MASTER
    elif server.type == ServerType.RENDER:
        server.worker_type = None
    if has_capabilities:
        if raw_capabilities is None:
            server.capabilities_override = None
            server.capabilities = list(server.reported_capabilities or ())
        else:
            normalized_caps = normalize_capabilities(raw_capabilities)
            server.capabilities = normalized_caps
            server.capabilities_override = list(normalized_caps)
    db.commit()
    db.refresh(server)
    return present_server(db, server)


@router.delete("/servers/{server_id}")
def delete_server(
    server_id: int,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    db.delete(load_removable(db, current_user, SERVERS, server_id))
    db.commit()
    return {"message": "Server deleted successfully"}


@router.get("/servers", response_model=Page[ServerResponseSchema])
def get_servers(
    params: PageParams = Depends(),
    principal: Principal = Depends(require_principal("servers:read")),
    db: Session = Depends(get_db),
):
    page = paginate(visible(db, principal, SERVERS), params, Server.id)
    page["items"] = present_servers(db, page["items"])
    return page


@router.get("/servers/capabilities/catalog", response_model=list[CapabilityCatalogItemSchema])
def get_capability_catalog(
    _principal: Principal = Depends(require_principal("servers:read")),
):
    """List all registered workload capabilities grouped by AI, RENDER, and GENERAL."""
    return list_capability_catalog()


@router.patch("/servers/{server_id}/capabilities", response_model=ServerResponseSchema)
def patch_server_capabilities(
    server_id: int,
    data: ServerCapabilitiesUpdateSchema,
    principal: Principal = Depends(require_principal("servers:write")),
    db: Session = Depends(get_db),
):
    """Replace, incrementally modify, or reset a compute node's workload capabilities."""
    server = update_server_capabilities(
        db,
        principal,
        server_id,
        capabilities=data.capabilities,
        add=data.add,
        remove=data.remove,
        reset_to_agent=data.reset_to_agent,
    )
    return present_server(db, server)


@router.get("/servers/networks")
def list_server_networks(
    principal: Principal = Depends(require_principal("servers:read")),
    db: Session = Depends(get_db),
):
    """Discover shared network fabrics across visible GPU nodes, grouped by subnet + NAT/site locality."""
    rows = visible(db, principal, SERVERS).options(joinedload(Server.pool)).order_by(Server.id).all()
    return discover_network_groups(rows)


@router.patch("/servers/networks/preference")
def update_network_preference(
    data: NetworkPreferenceUpdateSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Set or clear (None = auto fastest) the preferred shared subnet for distributed workloads on these nodes."""
    subnet = data.preferred_subnet.strip() if data.preferred_subnet else None
    updated: list[Server] = []
    for sid in data.server_ids:
        server = load_editable(db, current_user, SERVERS, sid)
        server.preferred_subnet = subnet
        updated.append(server)
    db.commit()
    rows = (
        visible(db, Principal.from_user(current_user), SERVERS)
        .options(joinedload(Server.pool))
        .order_by(Server.id)
        .all()
    )
    return discover_network_groups(rows)


@router.get("/servers/availability", response_model=ServerAvailabilityResponseSchema)
def get_server_availability(
    principal: Principal = Depends(require_principal("servers:read")),
    db: Session = Depends(get_db),
):
    """Count ONLINE schedulable workers available to the caller, overall and per workload capability."""
    from xgpu.config import get_settings

    cutoff = utcnow() - timedelta(seconds=get_settings().heartbeat_timeout_seconds)
    online = (
        db.query(Server)
        .options(joinedload(Server.pool).joinedload(ComputePool.access_rules))
        .filter(
            Server.status == ServerStatus.ONLINE,
            Server.lifecycle_state == NodeLifecycleState.SCHEDULABLE,
            Server.last_heartbeat_at >= cutoff,
        )
        .all()
    )
    visible_ids = {row.id for row in visible(db, principal, SERVERS).all()}
    user = db.get(User, principal.user_id) if principal.user_id is not None else None
    usable: list[Server] = []
    for srv in online:
        if srv.id in visible_ids:
            usable.append(srv)
        elif srv.pool is not None and user is not None and can_use_pool(srv.pool, user):
            usable.append(srv)
    caps: dict[str, int] = {}
    for srv in usable:
        for cap in srv.capabilities or ():
            caps[cap] = caps.get(cap, 0) + 1
    return ServerAvailabilityResponseSchema(online_workers=len(usable), capabilities=caps)


@router.get("/servers/provisions/{provision_id}", response_model=ServerProvisionResponseSchema)
def get_provision(
    provision_id: str,
    principal: Principal = Depends(require_principal("servers:read")),
    db: Session = Depends(get_db),
):
    """Poll status, logs, and result of a remote runtime provisioning directive."""
    return ServerProvisionResponseSchema.model_validate(get_server_provision(db, principal, provision_id))


@router.get("/servers/{server_id}", response_model=ServerResponseSchema)
def get_server(
    server_id: int,
    principal: Principal = Depends(require_principal("servers:read")),
    db: Session = Depends(get_db),
):
    return present_server(db, load_readable(db, principal, SERVERS, server_id))


@router.post("/servers/{server_id}/provisions", response_model=ServerProvisionResponseSchema)
def create_provision(
    server_id: int,
    data: ServerProvisionCreateSchema,
    principal: Principal = Depends(require_principal("servers:write")),
    db: Session = Depends(get_db),
):
    """Command a node agent to install a Python runtime, pull a Docker image, or verify tools."""
    row = create_server_provision(
        db,
        principal,
        server_id,
        kind=data.kind,
        preset=data.preset,
        python_version=data.python_version,
        torch_version=data.torch_version,
        packages=data.packages,
        image=data.image,
        tools=data.tools,
        version=data.version,
    )
    return ServerProvisionResponseSchema.model_validate(row)


@router.get("/servers/{server_id}/provisions", response_model=list[ServerProvisionResponseSchema])
def list_provisions(
    server_id: int,
    principal: Principal = Depends(require_principal("servers:read")),
    db: Session = Depends(get_db),
):
    """List recent remote runtime provisioning directives for a compute node."""
    return [ServerProvisionResponseSchema.model_validate(row) for row in list_server_provisions(db, principal, server_id)]


@router.get("/servers/{server_id}/verifications", response_model=list[ServerVerificationRecordSchema])
def list_server_verifications(
    server_id: int,
    rejected_only: bool = True,
    limit: int = 50,
    principal: Principal = Depends(require_principal("servers:read")),
    db: Session = Depends(get_db),
):
    """Recent verification verdicts for attempts run on this node, including rejection reasons."""
    from xgpu.jobs.domain import AttemptStatus, Verification
    from xgpu.jobs.models import Attempt, Job, Task

    server = load_readable(db, principal, SERVERS, server_id)
    capped = max(1, min(limit, 200))
    query = (
        db.query(Attempt, Task, Job)
        .join(Task, Task.id == Attempt.task_id)
        .join(Job, Job.id == Task.job_id)
        .filter(Attempt.server_id == server.id)
    )
    if rejected_only:
        query = query.filter(Attempt.status == AttemptStatus.REJECTED)
    else:
        query = query.filter(
            (Attempt.status == AttemptStatus.REJECTED)
            | (Task.verification.in_([Verification.PASSED, Verification.FAILED, Verification.INCONCLUSIVE]))
        )
    rows = query.order_by(Attempt.id.desc()).limit(capped).all()
    return [
        ServerVerificationRecordSchema(
            attempt_id=attempt.id,
            task_id=task.id,
            job_id=job.id,
            workload_type=job.workload_type,
            status=attempt.status.value,
            verification=task.verification.value,
            error=attempt.error,
            finished_at=attempt.finished_at,
        )
        for attempt, task, job in rows
    ]


# --- Node Lifecycle Operations (S05) ------------------------------------------------------------


@router.post("/servers/{server_id}/cordon", response_model=ServerResponseSchema)
def cordon_server(
    server_id: int,
    data: NodeLifecycleReasonSchema = NodeLifecycleReasonSchema(),
    principal: Principal = Depends(require_principal("servers:manage")),
    db: Session = Depends(get_db),
):
    """Block new task placements on this node while allowing running tasks to finish (S05)."""
    server = load_editable(db, principal, SERVERS, server_id, for_update=True)
    _apply_lifecycle_transition(
        db,
        server,
        principal,
        NodeLifecycleState.CORDONED,
        action="cordon",
        reason=data.reason or "cordoned by operator",
        now=utcnow(),
    )
    db.commit()
    db.refresh(server)
    return ServerResponseSchema.model_validate(server)


@router.post("/servers/{server_id}/uncordon", response_model=ServerResponseSchema)
def uncordon_server(
    server_id: int,
    data: NodeLifecycleReasonSchema = NodeLifecycleReasonSchema(),
    principal: Principal = Depends(require_principal("servers:manage")),
    db: Session = Depends(get_db),
):
    """Return a cordoned/maintenance/draining node to SCHEDULABLE; refuses QUARANTINED nodes (S05)."""
    server = load_editable(db, principal, SERVERS, server_id, for_update=True)
    _apply_lifecycle_transition(
        db,
        server,
        principal,
        NodeLifecycleState.SCHEDULABLE,
        action="uncordon",
        reason=data.reason,
        now=utcnow(),
    )
    db.commit()
    db.refresh(server)
    return ServerResponseSchema.model_validate(server)


@router.post("/servers/{server_id}/drain", response_model=ServerResponseSchema)
def drain_server(
    server_id: int,
    data: NodeDrainRequestSchema = NodeDrainRequestSchema(),
    principal: Principal = Depends(require_principal("servers:manage")),
    db: Session = Depends(get_db),
):
    """Cordon node and gracefully checkpoint/evict active attempts within ``grace_seconds`` (S05 + T04)."""
    now = utcnow()
    server = load_editable(db, principal, SERVERS, server_id, for_update=True)
    reason = data.reason or "node drain"
    remaining = drain_active_attempts(db, server, now, f"node draining: {reason}", data.grace_seconds)
    target = NodeLifecycleState.DRAINING if remaining > 0 else NodeLifecycleState.MAINTENANCE
    deadline = now + timedelta(seconds=data.grace_seconds) if remaining > 0 else None
    _apply_lifecycle_transition(
        db,
        server,
        principal,
        target,
        action="drain",
        reason=reason,
        now=now,
        drain_deadline_at=deadline,
    )
    db.commit()
    db.refresh(server)
    return ServerResponseSchema.model_validate(server)


@router.post("/servers/{server_id}/maintenance", response_model=ServerResponseSchema)
def enter_maintenance(
    server_id: int,
    data: NodeLifecycleReasonSchema = NodeLifecycleReasonSchema(),
    principal: Principal = Depends(require_principal("servers:manage")),
    db: Session = Depends(get_db),
):
    """Mark a node in MAINTENANCE state (non-schedulable, S05)."""
    server = load_editable(db, principal, SERVERS, server_id, for_update=True)
    _apply_lifecycle_transition(
        db,
        server,
        principal,
        NodeLifecycleState.MAINTENANCE,
        action="maintenance",
        reason=data.reason or "scheduled maintenance",
        now=utcnow(),
    )
    db.commit()
    db.refresh(server)
    return ServerResponseSchema.model_validate(server)


@router.post("/servers/{server_id}/quarantine", response_model=ServerResponseSchema)
def quarantine_server(
    server_id: int,
    data: NodeQuarantineRequestSchema,
    principal: Principal = Depends(require_principal("servers:manage")),
    db: Session = Depends(get_db),
):
    """Isolate an unhealthy node into QUARANTINED state; requires explicit manual unquarantine (S05)."""
    now = utcnow()
    server = load_editable(db, principal, SERVERS, server_id, for_update=True)
    if data.drain_active:
        drain_active_attempts(db, server, now, f"node quarantined: {data.reason}", data.grace_seconds)
    _apply_lifecycle_transition(
        db,
        server,
        principal,
        NodeLifecycleState.QUARANTINED,
        action="quarantine",
        reason=data.reason,
        now=now,
    )
    db.commit()
    db.refresh(server)
    return ServerResponseSchema.model_validate(server)


@router.post("/servers/{server_id}/unquarantine", response_model=ServerResponseSchema)
def unquarantine_server(
    server_id: int,
    data: NodeUnquarantineRequestSchema = NodeUnquarantineRequestSchema(),
    principal: Principal = Depends(require_principal("servers:manage")),
    db: Session = Depends(get_db),
):
    """Explicit manual operator unquarantine: moves QUARANTINED -> CORDONED (or SCHEDULABLE if requested, S05)."""
    server = load_editable(db, principal, SERVERS, server_id, for_update=True)
    if server.lifecycle_state != NodeLifecycleState.QUARANTINED:
        raise HTTPException(status_code=409, detail=f"Node is not QUARANTINED (current: {server.lifecycle_state.value})")
    target = NodeLifecycleState.SCHEDULABLE if data.schedulable else NodeLifecycleState.CORDONED
    _apply_lifecycle_transition(
        db,
        server,
        principal,
        target,
        action="unquarantine",
        reason=data.reason or "unquarantined by operator",
        now=utcnow(),
        allow_unquarantine=True,
    )
    db.commit()
    db.refresh(server)
    return ServerResponseSchema.model_validate(server)
