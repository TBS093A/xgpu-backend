"""ComputePool access evaluation and atomic lifecycle operations (independent of legacy ACLGroup, S03)."""

from __future__ import annotations

import ipaddress
from collections.abc import Sequence
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from xgpu.audit.service import record_audit
from xgpu.authz.policy import can_edit
from xgpu.compute.models import ComputePool, ComputePoolAccess, Server
from xgpu.errors import AccessDeniedError, ConflictError, InvalidInputError, NotFoundError
from xgpu.identity.models import User
from xgpu.scheduling.selectors import PoolAccessPolicy, PoolWorkloadKind


def can_manage_pool(user: User, pool: ComputePool) -> bool:
    """Admins and the pool owner can manage pool configuration and access rules."""
    return bool(user.is_admin or (pool.owner_id is not None and pool.owner_id == user.id))


def can_use_pool(pool: ComputePool, user: User, access_rules: list[ComputePoolAccess] | None = None) -> bool:
    """Whether ``user`` is allowed to schedule jobs onto ``pool``."""
    if pool.access_policy == PoolAccessPolicy.OPEN:
        return True
    if user.is_admin or (pool.owner_id is not None and pool.owner_id == user.id):
        return True
    rules = access_rules if access_rules is not None else list(pool.access_rules or [])
    for rule in rules:
        if not rule.allow_submit:
            continue
        if rule.user_id is not None and rule.user_id == user.id:
            return True
        if rule.role is not None and rule.role == user.role:
            return True
    return False


def allowed_pool_ids_for_users(
    db: Session,
    pools_by_id: dict[int, ComputePool],
    users_by_id: dict[int, User],
) -> dict[int, set[int]]:
    """Batch-compute allowed ComputePool IDs for a set of users in one query."""
    if not pools_by_id or not users_by_id:
        return {uid: set() for uid in users_by_id}
    rules = db.query(ComputePoolAccess).filter(ComputePoolAccess.pool_id.in_(list(pools_by_id))).all()
    rules_by_pool: dict[int, list[ComputePoolAccess]] = {pid: [] for pid in pools_by_id}
    for rule in rules:
        rules_by_pool[rule.pool_id].append(rule)

    allowed: dict[int, set[int]] = {}
    for uid, user in users_by_id.items():
        allowed[uid] = {
            pid
            for pid, pool in pools_by_id.items()
            if can_use_pool(pool, user, rules_by_pool.get(pid, []))
        }
    return allowed


def _normalize_optional_subnet(raw: str | None) -> str | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return str(ipaddress.ip_network(text, strict=False))
    except ValueError:
        raise InvalidInputError(f"Invalid CIDR subnet {raw!r}") from None


def _load_editable_servers(db: Session, user: User, server_ids: Sequence[int]) -> list[Server]:
    unique_ids = list(dict.fromkeys(int(sid) for sid in server_ids))
    if not unique_ids:
        return []
    rows = db.query(Server).filter(Server.id.in_(unique_ids)).all()
    by_id = {row.id: row for row in rows}
    ordered: list[Server] = []
    for sid in unique_ids:
        server = by_id.get(sid)
        if server is None:
            raise NotFoundError(f"Server #{sid} not found")
        if not can_edit(user, server, db=db):
            raise AccessDeniedError(f"Not enough permissions to assign server #{sid} to a compute pool")
        ordered.append(server)
    return ordered


def create_compute_pool(
    db: Session,
    user: User,
    *,
    name: str,
    description: str | None,
    workload_kind: PoolWorkloadKind,
    region: str,
    labels: dict[str, str],
    taints: list[dict[str, Any]],
    access_policy: PoolAccessPolicy,
    server_ids: Sequence[int] = (),
    preferred_subnet: str | None = None,
) -> ComputePool:
    """Create a ComputePool and optionally assign nodes (+ preferred distributed subnet) atomically."""
    subnet = _normalize_optional_subnet(preferred_subnet)
    servers = _load_editable_servers(db, user, server_ids)

    pool = ComputePool(
        owner_id=user.id,
        name=name,
        description=description,
        workload_kind=workload_kind,
        region=region,
        labels=dict(labels),
        taints=list(taints),
        access_policy=access_policy,
    )
    db.add(pool)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise ConflictError(f"Compute pool '{name}' already exists") from None

    for server in servers:
        server.pool_id = pool.id
        if subnet is not None:
            server.preferred_subnet = subnet

    record_audit(
        db,
        actor=user,
        action="pool.created",
        resource_type="compute_pool",
        resource_id=pool.id,
        after={
            "name": pool.name,
            "workload_kind": workload_kind.value if hasattr(workload_kind, "value") else str(workload_kind),
            "region": region,
            "server_ids": [s.id for s in servers],
            "preferred_subnet": subnet,
        },
    )
    db.commit()
    return (
        db.query(ComputePool)
        .options(selectinload(ComputePool.servers))
        .filter(ComputePool.id == pool.id)
        .one()
    )
