"""The organization dashboard: its groups (streams) and projects with members, nodes, work and spend.

One read model, aggregated with a handful of grouped queries (never one query per project), and
scoped to what the caller may see: the organization's owner and platform admins see everything;
anyone else sees the projects they are a member of and the groups that hold them or that they
belong to.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from xgpu.billing.models import AllocationUsage, ProjectBudget
from xgpu.clock import utcnow
from xgpu.compute.models import Server, ServerStatus
from xgpu.groups.models import Group, GroupMember
from xgpu.identity.models import User
from xgpu.jobs.domain import JobStatus
from xgpu.jobs.models import Job
from xgpu.tenancy.models import Organization, Project, ProjectMember
from xgpu.tenancy.service import can_manage_organization, readable_project_ids

SPEND_WINDOW = timedelta(days=30)


def _counts(db: Session, column, key, ids: list[int], *filters) -> dict[int, int]:
    if not ids:
        return {}
    rows = db.query(key, func.count(column)).filter(key.in_(ids), *filters).group_by(key).all()
    return {row[0]: int(row[1]) for row in rows}


def visible_organizations(db: Session, user: User) -> list[Organization]:
    """Organizations ``user`` owns or holds a project membership in (every one for an admin)."""
    query = db.query(Organization)
    if not user.is_admin:
        member_orgs = (
            db.query(Project.organization_id)
            .join(ProjectMember, ProjectMember.project_id == Project.id)
            .filter(ProjectMember.user_id == user.id)
        )
        group_orgs = (
            db.query(Group.organization_id)
            .outerjoin(GroupMember, GroupMember.group_id == Group.id)
            .filter((Group.admin_id == user.id) | (GroupMember.user_id == user.id))
        )
        query = query.filter(
            (Organization.owner_id == user.id)
            | Organization.id.in_(member_orgs)
            | Organization.id.in_(group_orgs)
        )
    return query.order_by(Organization.id).all()


def organization_overview(db: Session, user: User, org: Organization, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or utcnow()
    full = can_manage_organization(user, org)

    projects_q = db.query(Project).filter(Project.organization_id == org.id)
    if not full:
        projects_q = projects_q.filter(Project.id.in_(readable_project_ids(db, user) or {-1}))
    projects = projects_q.order_by(Project.name).all()
    project_ids = [p.id for p in projects]

    groups_q = db.query(Group).filter(Group.organization_id == org.id)
    if not full:
        own_groups = (
            db.query(Group.id)
            .outerjoin(GroupMember, GroupMember.group_id == Group.id)
            .filter((Group.admin_id == user.id) | (GroupMember.user_id == user.id))
        )
        holding = {p.group_id for p in projects if p.group_id is not None} or {-1}
        groups_q = groups_q.filter(Group.id.in_(own_groups) | Group.id.in_(holding))
    groups = groups_q.order_by(Group.name).all()
    group_ids = [g.id for g in groups]

    members = _counts(db, ProjectMember.id, ProjectMember.project_id, project_ids)
    servers = _counts(db, Server.id, Server.project_id, project_ids)
    online = _counts(db, Server.id, Server.project_id, project_ids, Server.status == ServerStatus.ONLINE)
    running = _counts(db, Job.id, Job.project_id, project_ids, Job.status == JobStatus.RUNNING)
    pending = _counts(db, Job.id, Job.project_id, project_ids, Job.status == JobStatus.PENDING)
    group_members = _counts(db, GroupMember.id, GroupMember.group_id, group_ids)

    spend: dict[int, Decimal] = defaultdict(Decimal)
    if project_ids:
        rows = (
            db.query(AllocationUsage.project_id, func.coalesce(func.sum(AllocationUsage.user_charge), 0))
            .filter(AllocationUsage.project_id.in_(project_ids), AllocationUsage.created_at >= now - SPEND_WINDOW)
            .group_by(AllocationUsage.project_id)
            .all()
        )
        spend.update({pid: Decimal(total or 0) for pid, total in rows})
    budgets = (
        {b.project_id: b for b in db.query(ProjectBudget).filter(ProjectBudget.project_id.in_(project_ids)).all()}
        if project_ids
        else {}
    )

    def money(value: Decimal | None) -> str | None:
        return None if value is None else str(Decimal(value).quantize(Decimal("0.01")))

    project_rows = []
    for p in projects:
        budget = budgets.get(p.id)
        project_rows.append(
            {
                "id": p.id,
                "slug": p.slug,
                "name": p.name,
                "description": p.description,
                "group_id": p.group_id,
                "owner_id": p.owner_id,
                "created_at": p.created_at,
                "member_count": members.get(p.id, 0),
                "server_count": servers.get(p.id, 0),
                "servers_online": online.get(p.id, 0),
                "jobs_running": running.get(p.id, 0),
                "jobs_pending": pending.get(p.id, 0),
                "spend_30d": money(spend.get(p.id, Decimal(0))),
                "budget": None
                if budget is None
                else {
                    "soft_limit": money(budget.soft_limit),
                    "hard_limit": money(budget.hard_limit),
                    "exceeded_policy": budget.exceeded_policy.value,
                },
            }
        )

    by_group: dict[int | None, list[int]] = defaultdict(list)
    for row in project_rows:
        by_group[row["group_id"]].append(row["id"])
    group_rows = [
        {
            "id": g.id,
            "name": g.name,
            "description": g.description,
            "admin_id": g.admin_id,
            "member_count": group_members.get(g.id, 0),
            "project_ids": by_group.get(g.id, []),
        }
        for g in groups
    ]

    return {
        "organization": {
            "id": org.id,
            "slug": org.slug,
            "name": org.name,
            "owner_id": org.owner_id,
            "created_at": org.created_at,
        },
        "can_manage": full,
        "groups": group_rows,
        "projects": project_rows,
        "ungrouped_project_ids": by_group.get(None, []),
        "totals": {
            "groups": len(group_rows),
            "projects": len(project_rows),
            "members": sum(members.values()),
            "servers": sum(servers.values()),
            "servers_online": sum(online.values()),
            "jobs_running": sum(running.values()),
            "jobs_pending": sum(pending.values()),
            "spend_30d": money(sum(spend.values(), Decimal(0))),
        },
        "spend_window_days": SPEND_WINDOW.days,
    }
