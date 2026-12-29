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
from xgpu.compute.network import discover_network_groups, node_fabric_keys
from xgpu.errors import AccessDeniedError, ConflictError, InvalidInputError, NotFoundError
from xgpu.events.outbox import emit, server_topic
from xgpu.identity.models import User
from xgpu.scheduling.selectors import PoolAccessPolicy, PoolWorkloadKind

FABRIC_SUBNET_LABEL = "fabric.subnet"
FABRIC_LOCATION_LABEL = "fabric.location"
FABRIC_AUTO_MERGE_LABEL = "fabric.auto_merge"
FABRIC_PIN_SUBNET_LABEL = "fabric.pin_subnet"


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


def assign_servers_to_pool(
    db: Session,
    user: User,
    pool_id: int,
    *,
    server_ids: Sequence[int],
    preferred_subnet: str | None = None,
) -> ComputePool:
    """Atomically merge one or more editable servers into an existing ComputePool."""
    pool = db.get(ComputePool, pool_id)
    if pool is None:
        raise NotFoundError("Compute pool not found")
    if not can_manage_pool(user, pool):
        raise AccessDeniedError("Not enough permissions to manage this compute pool")

    subnet = _normalize_optional_subnet(preferred_subnet)
    servers = _load_editable_servers(db, user, server_ids)
    if not servers:
        raise InvalidInputError("Select at least one server to merge into the compute pool")

    for server in servers:
        server.pool_id = pool.id
        if subnet is not None:
            server.preferred_subnet = subnet
        emit(db, server_topic(server.id), "server.pool_assigned", server_id=server.id, pool_id=pool.id)

    record_audit(
        db,
        actor=user,
        action="pool.nodes.merged",
        resource_type="compute_pool",
        resource_id=pool.id,
        after={
            "pool_name": pool.name,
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


def remove_server_from_pool(
    db: Session,
    user: User,
    pool_id: int,
    server_id: int,
) -> ComputePool:
    """Remove a single compute node from a ComputePool without deleting the node."""
    pool = db.get(ComputePool, pool_id)
    if pool is None:
        raise NotFoundError("Compute pool not found")
    if not can_manage_pool(user, pool):
        raise AccessDeniedError("Not enough permissions to manage this compute pool")

    server = db.get(Server, server_id)
    if server is None:
        raise NotFoundError(f"Server #{server_id} not found")
    if not can_edit(user, server, db=db):
        raise AccessDeniedError(f"Not enough permissions to modify server #{server_id}")
    if server.pool_id != pool.id:
        raise InvalidInputError(f"Server #{server_id} does not belong to pool '{pool.name}'")

    server.pool_id = None
    server.pool = None
    emit(db, server_topic(server.id), "server.pool_removed", server_id=server.id, pool_id=pool.id)
    record_audit(
        db,
        actor=user,
        action="pool.node.removed",
        resource_type="compute_pool",
        resource_id=pool.id,
        after={"pool_name": pool.name, "removed_server_id": server.id},
    )
    db.commit()
    return (
        db.query(ComputePool)
        .options(selectinload(ComputePool.servers))
        .filter(ComputePool.id == pool.id)
        .one()
    )


def merge_compute_pools(
    db: Session,
    user: User,
    target_pool_id: int,
    *,
    source_pool_id: int,
    delete_source: bool = True,
) -> ComputePool:
    """Atomically move all nodes from ``source_pool_id`` into ``target_pool_id``."""
    if target_pool_id == source_pool_id:
        raise InvalidInputError("Cannot merge a compute pool into itself")

    target = (
        db.query(ComputePool)
        .options(selectinload(ComputePool.servers))
        .filter(ComputePool.id == target_pool_id)
        .first()
    )
    if target is None:
        raise NotFoundError("Target compute pool not found")
    if not can_manage_pool(user, target):
        raise AccessDeniedError("Not enough permissions to manage the target compute pool")

    source = (
        db.query(ComputePool)
        .options(selectinload(ComputePool.servers))
        .filter(ComputePool.id == source_pool_id)
        .first()
    )
    if source is None:
        raise NotFoundError("Source compute pool not found")
    if not can_manage_pool(user, source):
        raise AccessDeniedError("Not enough permissions to manage the source compute pool")

    source_servers = list(source.servers or ())
    for server in source_servers:
        if not can_edit(user, server, db=db):
            raise AccessDeniedError(f"Not enough permissions to move server #{server.id}")

    moved_ids: list[int] = []
    for server in source_servers:
        server.pool_id = target.id
        server.pool = target
        moved_ids.append(server.id)
        emit(db, server_topic(server.id), "server.pool_assigned", server_id=server.id, pool_id=target.id)

    source_name = source.name
    if delete_source:
        db.flush()
        db.delete(source)

    record_audit(
        db,
        actor=user,
        action="pool.merged",
        resource_type="compute_pool",
        resource_id=target.id,
        after={
            "target_pool": target.name,
            "source_pool_id": source_pool_id,
            "source_pool_name": source_name,
            "moved_server_ids": sorted(moved_ids),
            "deleted_source": delete_source,
        },
    )
    db.commit()
    return (
        db.query(ComputePool)
        .options(selectinload(ComputePool.servers))
        .filter(ComputePool.id == target.id)
        .one()
    )


def pool_network_fabrics(pool: ComputePool) -> list[dict[str, Any]]:
    """Compute detected network fabrics shared among the nodes currently in ``pool``."""
    servers = sorted((pool.servers or ()), key=lambda s: s.id)
    if not servers:
        return []
    return discover_network_groups(servers)["fabrics"]


def _pool_matches_fabric(pool: ComputePool, loc_key: str, subnet: str) -> bool:
    labels = pool.labels or {}
    if str(labels.get(FABRIC_AUTO_MERGE_LABEL, "")).strip().lower() != "true":
        return False
    if str(labels.get(FABRIC_SUBNET_LABEL, "")).strip() != subnet:
        return False
    pool_loc = str(labels.get(FABRIC_LOCATION_LABEL, "")).strip()
    if pool_loc:
        return pool_loc == loc_key
    # If fabric.location was omitted, require an existing member on the exact same (loc_key, subnet).
    for member in pool.servers or ():
        if any(m_loc == loc_key and m_sub == subnet for m_loc, m_sub, _ in node_fabric_keys(member)):
            return True
    return False


def auto_merge_node_into_fabric_pool(db: Session, server: Server) -> ComputePool | None:
    """Auto-assign an unassigned node to an existing auto-merge ComputePool on the same network fabric.

    Guardrails:
    - Never moves a node that already belongs to a ComputePool (``server.pool_id is not None``).
    - Never crosses ownership boundaries (only pools owned by the node's owner).
    - Matches exact ``(location_key, subnet)`` so identical RFC1918 subnets behind different NAT IPs never collide.
    """
    if server.pool_id is not None or server.user_id is None:
        return None
    fabrics = node_fabric_keys(server)
    if not fabrics:
        return None

    candidate_pools = (
        db.query(ComputePool)
        .options(selectinload(ComputePool.servers))
        .filter(ComputePool.owner_id == server.user_id)
        .order_by(ComputePool.id.asc())
        .all()
    )
    if not candidate_pools:
        return None

    for loc_key, subnet, _score in fabrics:
        for pool in candidate_pools:
            if not _pool_matches_fabric(pool, loc_key, subnet):
                continue
            server.pool_id = pool.id
            server.pool = pool
            labels = pool.labels or {}
            if server.preferred_subnet is None and str(labels.get(FABRIC_PIN_SUBNET_LABEL, "")).lower() == "true":
                server.preferred_subnet = subnet
            emit(
                db,
                server_topic(server.id),
                "server.pool_auto_merged",
                server_id=server.id,
                pool_id=pool.id,
                subnet=subnet,
                location_key=loc_key,
            )
            record_audit(
                db,
                actor=("agent", str(server.id)),
                action="pool.nodes.auto_merged",
                resource_type="compute_pool",
                resource_id=pool.id,
                after={"server_id": server.id, "subnet": subnet, "location_key": loc_key},
            )
            return pool
    return None
