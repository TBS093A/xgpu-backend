"""Agent protocol (v1): nodes pull work with heartbeats, so they work behind NAT without inbound ports.

    PUT  /agent/v1/self                     resources, capabilities, site, labels, address
    POST /agent/v1/heartbeat                renews leases; returns new assignments and attempts to stop
    POST /agent/v1/attempts/{id}/events     status / progress / log lines of one attempt

Auth: ``Authorization: Bearer <server token>`` (the token returned by POST /servers).
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from xgpu.admission.images import ImageAdmissionDenied, ImageAdmissionMode, check_image_admission
from xgpu.auth.deps import get_current_server
from xgpu.clock import utcnow
from xgpu.compute.capabilities import apply_agent_capabilities
from xgpu.compute.lifecycle import NodeLifecycleState
from xgpu.compute.models import Server, ServerStatus
from xgpu.compute.network import (
    best_interface_address,
    extract_client_public_ip,
    normalize_interfaces,
    select_best_shared_network,
)
from xgpu.compute.pools import auto_merge_node_into_fabric_pool
from xgpu.compute.provisioning import pending_provisions_for_agent, record_provision_event
from xgpu.config import get_settings
from xgpu.db import get_db
from xgpu.events.outbox import emit, server_topic
from xgpu.jobs import service
from xgpu.jobs.domain import ATTEMPT_ACTIVE, AttemptStatus, InvalidTransition
from xgpu.jobs.models import Attempt, Task
from xgpu.scheduling.node_queue import node_work
from xgpu.storage.base import Storage
from xgpu.storage.deps import get_storage
from xgpu.workloads.base import AssignmentContext, WorkloadError, get_workload

router = APIRouter(prefix="/agent/v1", tags=["agent"])


class AgentSelfSchema(BaseModel):
    gpu: list[dict[str, Any]] | None = None
    cpu: dict[str, Any] | None = None
    ram: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    site: str | None = None
    labels: dict[str, str] | None = None
    # how the other nodes of the site reach this one (an overlay IP or host name); gangs need it
    address: str | None = Field(default=None, max_length=255, pattern=r"^[A-Za-z0-9][A-Za-z0-9.:-]*$")
    # auto-discovered active non-loopback IPv4 interfaces reported by the agent
    network_interfaces: list[dict[str, Any]] | None = None
    # the agent's build (release version or commit), optional XGPU Desktop version, and runner
    agent_version: str | None = Field(default=None, max_length=64)
    desktop_version: str | None = Field(default=None, max_length=64)
    runner: str | None = Field(default=None, max_length=16)


class HeartbeatSchema(BaseModel):
    running_attempt_ids: list[int] = Field(default_factory=list)
    metrics: dict[str, Any] | None = None


class AttemptEventSchema(BaseModel):
    status: Literal["RUNNING", "SUCCEEDED", "FAILED", "CHECKPOINT_SAVED"] | None = None
    progress: float | None = Field(default=None, ge=0.0, le=1.0)
    log_lines: list[str] | None = Field(default=None, max_length=1000)
    error: str | None = Field(default=None, max_length=10_000)
    ready: bool | None = None


class AgentShutdownSchema(BaseModel):
    grace_seconds: int = Field(default=60, ge=0, le=3600)
    reason: str | None = Field(default="controlled agent shutdown", max_length=500)


class ProvisionEventSchema(BaseModel):
    status: Literal["RUNNING", "SUCCEEDED", "FAILED"]
    log_lines: list[str] | None = Field(default=None, max_length=1000)
    error: str | None = Field(default=None, max_length=10_000)
    result: dict[str, Any] | None = None


def _mark_alive(server: Server, now: datetime) -> None:
    server.last_heartbeat_at = now
    server.status = ServerStatus.ONLINE


def _restore_after_controlled_shutdown(db: Session, server: Server, now: datetime) -> None:
    """Return a node to SCHEDULABLE when its agent re-registers after a self-initiated controlled shutdown."""
    if (
        server.lifecycle_state not in (NodeLifecycleState.DRAINING, NodeLifecycleState.MAINTENANCE)
        or (server.lifecycle_reason or "").strip() != "controlled agent shutdown"
    ):
        return
    previous_state = server.lifecycle_state.value
    server.lifecycle_state = NodeLifecycleState.SCHEDULABLE
    server.lifecycle_reason = None
    server.drain_deadline_at = None
    server.lifecycle_updated_at = now
    emit(
        db,
        server_topic(server.id),
        "server.lifecycle_changed",
        server_id=server.id,
        previous_state=previous_state,
        lifecycle_state=NodeLifecycleState.SCHEDULABLE.value,
        reason="agent re-registered after controlled shutdown",
    )


@router.get("/work")
def node_work_view(
    limit: int = 50,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    """For the node's own UI (the desktop): what it runs now and the pending work it could take.
    Read-only, unlike the heartbeat: it neither marks the node alive nor assigns anything."""
    work = node_work(db, server, limit=max(1, min(limit, 200)))
    return {
        "server_id": server.id,
        "tasks_limit": server.tasks_limit,
        "active": [w.model_dump() for w in work.active],
        "queue": [asdict(q) for q in work.queue],
    }


@router.put("/self")
def update_self(
    data: AgentSelfSchema,
    request: Request,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    if data.gpu is not None:
        server.gpu = data.gpu
    if data.cpu is not None:
        server.cpu = data.cpu
    if data.ram is not None:
        server.ram = data.ram
    apply_agent_capabilities(server, data.capabilities)
    if data.site:
        server.site = data.site
    if data.network_interfaces is not None:
        server.network_interfaces = normalize_interfaces(data.network_interfaces)
    if data.address is not None:
        server.address = data.address
    elif not server.address and server.network_interfaces:
        server.address = best_interface_address(server.network_interfaces)
    detected_public_ip = extract_client_public_ip(
        request.headers,
        request.client.host if request.client else None,
    )
    if detected_public_ip:
        server.public_ip = detected_public_ip
    auto_merge_node_into_fabric_pool(db, server)
    if data.labels is not None:
        server.labels = data.labels
    # set every registration: an agent too old to say stays visibly unknown, not a stale version
    server.agent_version = data.agent_version
    server.desktop_version = data.desktop_version
    server.agent_runner = data.runner
    now = utcnow()
    _restore_after_controlled_shutdown(db, server, now)
    _mark_alive(server, now)
    emit(db, server_topic(server.id), "server.online", server_id=server.id)
    db.commit()
    return {
        "server_id": server.id,
        "status": server.status,
        "capabilities": server.capabilities,
        "site": server.site,
        "pool_id": server.pool_id,
        "pool_name": server.pool_name,
        "tasks_limit": server.tasks_limit,
    }


class _FabricServerProxy:
    """Read-only proxy overriding ``server.address`` for a gang's chosen shared subnet without mutating ORM."""

    def __init__(self, server: Server, address: str) -> None:
        self._server = server
        self.address = address

    def __getattr__(self, name: str) -> Any:
        return getattr(self._server, name)


class _FabricPeerProxy:
    def __init__(self, peer: Attempt, address: str) -> None:
        self._peer = peer
        self.server = _FabricServerProxy(peer.server, address)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._peer, name)


def _apply_shared_fabric(peers: list[Attempt], job_params: dict[str, Any]):
    if len(peers) <= 1:
        return peers, None
    preferred = job_params.get("network_subnet") if isinstance(job_params, dict) else None
    selection = select_best_shared_network([p.server for p in peers], preferred_subnet=preferred)
    if selection is None:
        return peers, None
    wrapped = [
        _FabricPeerProxy(p, selection.peers[p.server_id].ip) if p.server_id in selection.peers else p
        for p in peers
    ]
    return wrapped, selection


def _build_assignment(db: Session, attempt: Attempt, storage: Storage):
    task = attempt.task
    job = task.job
    workload = get_workload(job.workload_type)
    peers = (
        db.query(Attempt)
        .join(Task, Task.id == Attempt.task_id)
        .filter(Task.group_id == task.group_id, Attempt.status.in_(list(ATTEMPT_ACTIVE)))
        .order_by(Task.rank)
        .all()
    )
    routed_peers, fabric = _apply_shared_fabric(peers, job.params or {})
    assignment = workload.build_assignment(
        AssignmentContext(job=job, task=task, attempt=attempt, peers=routed_peers, storage=storage)
    )
    if fabric is not None and assignment.network and assignment.network.get("mode") == "site":
        ep = fabric.peers.get(attempt.server_id)
        if ep is not None:
            assignment.network = {
                **assignment.network,
                "interface": ep.interface,
                "bind_address": ep.ip,
                "subnet": fabric.subnet,
            }
    if (
        not task.is_check
        and assignment.outputs
        and assignment.outputs.get("prefix")
        and not assignment.outputs.get("sync_dirs")
    ):
        from xgpu.workloads.outputs import attempt_output_prefix

        iso_prefix = attempt_output_prefix(assignment.outputs["prefix"], attempt.id)
        assignment.outputs = {
            **assignment.outputs,
            "prefix": iso_prefix,
            "upload": storage.presign_post(iso_prefix),
        }
    return job, task, workload, assignment


def _assignment_payload(db: Session, attempt: Attempt, storage: Storage) -> dict:
    job, task, workload, assignment = _build_assignment(db, attempt, storage)
    settings = get_settings()
    check_image_admission(
        db,
        mode=ImageAdmissionMode.parse(settings.image_admission),
        image=assignment.image,
        project_id=job.project_id,
        user_supplied=workload.user_supplied_image,
    )
    req = workload.requirements(workload.parse(job.params))
    payload = {
        "protocol_version": 2,
        "attempt_id": attempt.id,
        "job_id": job.id,
        "task_id": task.id,
        "workload_type": job.workload_type,
        "rank": task.rank,
        "group_size": task.group.size,
        "lease_seconds": settings.lease_seconds,
        "presign_expires_in_seconds": settings.presign_seconds,
        # Full declarative requirements (backward-compatible with v1 agents reading gpu / min_gpu_memory_mb)
        "requirements": req.to_wire(),
        # Exact reserved hardware devices and CPU/RAM limits assigned by the scheduler (R02)
        "allocation": {
            "gpu_uuids": list(attempt.allocated_gpu_uuids or []),
            "cpu_cores": float(attempt.allocated_cpu_cores or 0.0),
            "ram_mb": int(attempt.allocated_ram_mb or 0),
        },
        # the whole container output, uploaded by the agent before it reports the final status
        "log": {"upload": storage.presign_put(service.attempt_log_key(job, attempt.id))},
        **asdict(assignment),
    }
    if attempt.traceparent:
        payload["traceparent"] = attempt.traceparent
    if job.secret_refs:
        # names only: the agent resolves values via POST /agent/v1/attempts/{id}/secrets (G04)
        payload["secret_refs"] = list(job.secret_refs)
    return payload


def _collect_pending_assignments(
    db: Session,
    server: Server,
    storage: Storage,
    running_ids: set[int],
    now: datetime,
    lease_until: datetime,
) -> list[dict]:
    pending = (
        db.query(Attempt)
        .filter(Attempt.server_id == server.id, Attempt.status == AttemptStatus.ASSIGNED)
        .order_by(Attempt.id)
        .all()
    )
    assignments: list[dict] = []
    for attempt in pending:
        if attempt.id in running_ids:
            continue
        attempt.lease_expires_at = lease_until
        try:
            assignments.append(_assignment_payload(db, attempt, storage))
        except ImageAdmissionDenied as exc:  # SEC08: never hand the node an unadmitted image
            service.fail_attempt(db, storage, attempt, now, f"admission denied: {exc}")
        except WorkloadError as exc:  # isolate a broken assignment so the node's heartbeat still succeeds
            service.fail_attempt(db, storage, attempt, now, f"assignment build failed: {exc}")
    return assignments


@router.post("/heartbeat")
def heartbeat(
    data: HeartbeatSchema,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    settings = get_settings()
    now = utcnow()
    _mark_alive(server, now)
    if data.metrics is not None:
        server.last_metrics = data.metrics
        emit(db, server_topic(server.id), "server.metrics", server_id=server.id, metrics=data.metrics)

    running_ids = set(data.running_attempt_ids)
    reported, busy = {}, set()
    if running_ids:
        # An attempt locked by a request changing its job (lock order: job first) is skipped,
        # not waited for: its lease is renewed by the next heartbeat.
        reported = {
            a.id: a
            for a in db.query(Attempt)
            .filter(Attempt.id.in_(running_ids))
            .order_by(Attempt.id)
            .with_for_update(skip_locked=True)
            .all()
        }
        missing = running_ids - set(reported)
        if missing:
            busy = {row.id for row in db.query(Attempt.id).filter(Attempt.id.in_(missing))}
    stop = []
    checkpoints = []
    lease_until = now + timedelta(seconds=settings.lease_seconds)
    for attempt_id in sorted(running_ids - busy):
        attempt = reported.get(attempt_id)
        if attempt is None or attempt.server_id != server.id or attempt.status not in ATTEMPT_ACTIVE:
            stop.append(attempt_id)  # cancelled, lost, reassigned or unknown: the node must stop it
        else:
            attempt.lease_expires_at = lease_until
            if attempt.status == AttemptStatus.CHECKPOINT_REQUESTED:
                remaining_s = (
                    max(0, int((attempt.checkpoint_deadline_at - now).total_seconds()))
                    if attempt.checkpoint_deadline_at is not None
                    else 0
                )
                checkpoints.append(
                    {
                        "attempt_id": attempt.id,
                        "grace_seconds": remaining_s,
                        "deadline_at": (
                            attempt.checkpoint_deadline_at.isoformat()
                            if attempt.checkpoint_deadline_at is not None
                            else None
                        ),
                        "reason": attempt.checkpoint_reason or "checkpoint requested",
                    }
                )

    assignments = _collect_pending_assignments(db, server, storage, running_ids, now, lease_until)
    provisions = pending_provisions_for_agent(db, server.id)
    db.commit()
    return {
        "assignments": assignments,
        "cancel": stop,
        "checkpoint": checkpoints,
        "provisions": provisions,
        "lifecycle_state": (server.lifecycle_state or NodeLifecycleState.SCHEDULABLE).value,
        "heartbeat_interval_seconds": max(1, settings.lease_seconds // 4),
        # the owner can change it at any time (PUT /servers/{id}); agents size their slots by it
        "tasks_limit": server.tasks_limit,
    }


def _lock_leased_attempt(db: Session, server: Server, attempt_id: int, now: datetime) -> Attempt:
    """Lock an attempt and verify it belongs to ``server``, is active, and holds a valid lease."""
    attempt = service.lock_attempt(db, attempt_id)
    if attempt is None or attempt.server_id != server.id:
        raise HTTPException(status_code=404, detail="Attempt not found")
    if attempt.status not in ATTEMPT_ACTIVE:
        raise HTTPException(status_code=409, detail=f"Attempt is no longer active ({attempt.status.value})")
    if attempt.lease_expires_at is None or attempt.lease_expires_at <= now:
        raise HTTPException(status_code=409, detail="Attempt lease has expired")
    return attempt


@router.post("/attempts/{attempt_id}/transfer-refresh")
def refresh_transfer_credentials(
    attempt_id: int,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """Re-mint short-lived presigned transfer URLs/policies for an active, leased attempt (T01).

    Refuses attempts owned by another node (404), non-active attempts (409), or attempts whose
    lease has already expired (409).
    """
    now = utcnow()
    attempt = _lock_leased_attempt(db, server, attempt_id, now)
    job, _task, _workload, assignment = _build_assignment(db, attempt, storage)
    settings = get_settings()
    _mark_alive(server, now)
    db.commit()
    return {
        "attempt_id": attempt.id,
        "expires_in_seconds": settings.presign_seconds,
        "inputs": assignment.inputs,
        "outputs": assignment.outputs,
        "log": {"upload": storage.presign_put(service.attempt_log_key(job, attempt.id))},
    }


@router.post("/attempts/{attempt_id}/secrets")
def resolve_attempt_secrets(
    attempt_id: int,
    request: Request,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    """Resolve ONLY the project-scoped secret_refs declared on this active, leased attempt's job (G04).

    Always returns the latest rotated version for each authorized secret and writes an immutable,
    value-free audit event.
    """
    from xgpu.audit.service import record_audit

    now = utcnow()
    attempt = _lock_leased_attempt(db, server, attempt_id, now)
    job = attempt.task.job
    secret_names = list(job.secret_refs or [])
    if not secret_names or job.project_id is None:
        return {"attempt_id": attempt.id, "secrets": {}}

    store = request.app.state.secret_store
    resolved_payload: dict[str, dict[str, Any]] = {}
    versions_read: dict[str, int] = {}
    secret_values: list[str] = []
    for name in secret_names:
        resolved = store.resolve_latest(db, project_id=job.project_id, name=name)
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"Authorized secret '{name}' is no longer available")
        resolved_payload[name] = {
            "version": resolved.version,
            "kind": resolved.kind.value,
            "value": resolved.value,
        }
        versions_read[name] = resolved.version
        secret_values.append(resolved.value)

    record_audit(
        db,
        actor=("agent", f"server:{server.id}"),
        action="secret.accessed_by_attempt",
        resource_type="attempt",
        resource_id=attempt.id,
        project_id=job.project_id,
        after={"job_id": job.id, "secret_versions": versions_read},
        secret_values=secret_values,
        now=now,
    )
    _mark_alive(server, now)
    db.commit()
    return {"attempt_id": attempt.id, "secrets": resolved_payload}


@router.post("/attempts/{attempt_id}/events")
def attempt_event(  # noqa: C901, PLR0912
    attempt_id: int,
    event: AttemptEventSchema,
    request: Request,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    from xgpu.telemetry.tracing import new_span_id, parse_traceparent, record_span

    attempt = service.lock_attempt(db, attempt_id)
    if attempt is None or attempt.server_id != server.id:
        raise HTTPException(status_code=404, detail="Attempt not found")
    if attempt.status not in ATTEMPT_ACTIVE:
        return {"accepted": False, "stop": True, "status": attempt.status}

    now = utcnow()
    _mark_alive(server, now)
    job = attempt.task.job
    job_id = job.id
    project_id = job.project_id
    task_id = attempt.task_id
    attempt_tp_raw = attempt.traceparent
    started_at = attempt.started_at or now
    try:
        if (
            event.status == "RUNNING"
            or event.ready is True
            or (event.status is None and attempt.status == AttemptStatus.ASSIGNED)
        ):
            service.start_attempt(db, attempt, now, get_settings().lease_seconds)
            started_at = attempt.started_at or started_at
        service.report_progress(db, attempt, event.progress, event.log_lines)
        if attempt.ready_at is None and (
            event.ready is True
            or any(str(line).lstrip().startswith("Ready (") for line in (event.log_lines or ()))
        ):
            attempt.ready_at = now
            service.report_progress(db, attempt, 1.0, None)
        if event.status == "SUCCEEDED":
            service.complete_attempt(db, storage, attempt, now)
        elif event.status == "FAILED":
            service.fail_attempt(db, storage, attempt, now, event.error or "failed on node")
        elif event.status == "CHECKPOINT_SAVED":
            service.complete_checkpoint_preemption(db, attempt, now, hard_stop=False)
    except InvalidTransition as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    db.commit()

    if event.status in ("SUCCEEDED", "FAILED"):
        attempt_tp = parse_traceparent(attempt_tp_raw)
        req_tp = parse_traceparent(request.headers.get("traceparent"))
        trace_id: str | None = None
        span_id: str | None = None
        parent_span_id: str | None = None
        if attempt_tp is not None:
            trace_id = attempt_tp[0]
            parent_span_id = attempt_tp[1]
            if req_tp is not None and req_tp[0] == trace_id and req_tp[1] != parent_span_id:
                span_id = req_tp[1]
            else:
                span_id = new_span_id()
        elif req_tp is not None:
            trace_id = req_tp[0]
            span_id = req_tp[1]
        if trace_id is not None and span_id is not None:
            duration_ms = max(0.0, (now - started_at).total_seconds() * 1000.0)
            record_span(
                getattr(request.app.state, "telemetry_store", None),
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                service="xgpu-agent",
                name="agent.execute",
                project_id=project_id,
                status="OK" if event.status == "SUCCEEDED" else "ERROR",
                attributes={
                    "job_id": job_id,
                    "task_id": task_id,
                    "attempt_id": attempt.id,
                    "server_id": server.id,
                },
                started_at=started_at,
                duration_ms=round(duration_ms, 3),
            )
    return {"accepted": True, "stop": attempt.status not in ATTEMPT_ACTIVE, "status": attempt.status}


@router.post("/shutdown")
def agent_controlled_shutdown(
    data: AgentShutdownSchema = AgentShutdownSchema(),
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    """Controlled agent stop (S05): blocks new placements and requests graceful checkpoints instead of
    immediately failing/restarting all running attempts."""
    now = utcnow()
    reason = data.reason or "controlled agent shutdown"
    active = (
        db.query(Attempt)
        .filter(Attempt.server_id == server.id, Attempt.status.in_(list(ATTEMPT_ACTIVE)))
        .order_by(Attempt.id)
        .with_for_update()
        .all()
    )
    checkpoint_ids: list[int] = []
    for attempt in active:
        outcome = service.request_graceful_preemption(
            db, attempt, now, reason, grace_seconds=data.grace_seconds
        )
        if outcome in ("checkpoint_requested", "already_requested"):
            checkpoint_ids.append(attempt.id)

    # Preserve QUARANTINED if already quarantined; otherwise move into DRAINING or MAINTENANCE.
    current = server.lifecycle_state or NodeLifecycleState.SCHEDULABLE
    if current != NodeLifecycleState.QUARANTINED:
        target = NodeLifecycleState.DRAINING if checkpoint_ids else NodeLifecycleState.MAINTENANCE
        server.lifecycle_state = target
        server.lifecycle_reason = reason
        server.lifecycle_updated_at = now
        server.drain_deadline_at = now + timedelta(seconds=data.grace_seconds) if checkpoint_ids else None
        emit(
            db,
            server_topic(server.id),
            "server.lifecycle_changed",
            server_id=server.id,
            previous_state=current.value,
            lifecycle_state=target.value,
            reason=reason,
        )
    db.commit()
    return {
        "server_id": server.id,
        "lifecycle_state": (server.lifecycle_state or NodeLifecycleState.SCHEDULABLE).value,
        "checkpoint_attempt_ids": checkpoint_ids,
        "grace_seconds": data.grace_seconds,
    }


@router.post("/provisions/{provision_id}/events")
def post_provision_event(
    provision_id: str,
    data: ProvisionEventSchema,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    """Report status, logs, and result of a remote runtime provisioning directive."""
    _mark_alive(server, utcnow())
    row = record_provision_event(
        db,
        server.id,
        provision_id,
        status=data.status,
        log_lines=data.log_lines,
        error=data.error,
        result=data.result,
    )
    return {"id": row.id, "status": row.status}
