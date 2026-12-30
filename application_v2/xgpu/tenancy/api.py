"""Organizations, Projects, Memberships, ServiceAccounts & PAT REST API (G01 + G03)."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from xgpu.auth.deps import get_current_active_user, get_current_principal, require_principal
from xgpu.auth.principal import Principal
from xgpu.clock import utcnow
from xgpu.db import get_db
from xgpu.groups.models import Group
from xgpu.identity.models import User
from xgpu.tenancy.models import (
    AccessToken,
    Organization,
    PrincipalKind,
    Project,
    ProjectMember,
    ProjectRole,
    ServiceAccount,
)
from xgpu.tenancy.overview import organization_overview, visible_organizations
from xgpu.tenancy.service import (
    can_manage_organization,
    can_manage_project,
    can_read_project,
    issue_access_token,
    load_organization,
    project_member,
    readable_project_ids,
    require_organization_manager,
    revoke_access_token,
    revoke_user_project_tokens,
)

router = APIRouter(tags=["tenancy"])


# --- Schemas -------------------------------------------------------------------------------------


class OrgCreateSchema(BaseModel):
    slug: str = Field(min_length=1, max_length=128, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    name: str = Field(min_length=1, max_length=200)
    storage_soft_quota_bytes: int | None = Field(default=None, ge=0)
    storage_hard_quota_bytes: int | None = Field(default=None, ge=0)


class OrgResponseSchema(BaseModel):
    id: int
    slug: str
    name: str
    owner_id: int | None
    storage_soft_quota_bytes: int | None = None
    storage_hard_quota_bytes: int | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class StorageQuotaUpdateSchema(BaseModel):
    storage_soft_quota_bytes: int | None = Field(default=None, ge=0)
    storage_hard_quota_bytes: int | None = Field(default=None, ge=0)


class ProjectCreateSchema(BaseModel):
    slug: str = Field(min_length=1, max_length=128, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=500)
    group_id: int | None = None
    max_priority: int | None = Field(default=None, ge=-100, le=100)
    max_guest_tasks: int | None = Field(default=None, ge=0)
    storage_soft_quota_bytes: int | None = Field(default=None, ge=0)
    storage_hard_quota_bytes: int | None = Field(default=None, ge=0)


class ProjectGroupSchema(BaseModel):
    group_id: int | None  # None takes the project out of its group


class ProjectResponseSchema(BaseModel):
    id: int
    organization_id: int
    group_id: int | None = None
    slug: str
    name: str
    description: str | None = None
    owner_id: int | None = None
    max_priority: int | None = None
    max_guest_tasks: int | None = None
    storage_soft_quota_bytes: int | None = None
    storage_hard_quota_bytes: int | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ProjectMemberUpsertSchema(BaseModel):
    user_id: int
    role: ProjectRole = ProjectRole.MEMBER


class ProjectMemberResponseSchema(BaseModel):
    id: int
    project_id: int
    user_id: int
    role: ProjectRole
    created_at: datetime

    model_config = {"from_attributes": True}


class ServiceAccountCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    description: str | None = Field(default=None, max_length=500)


class ServiceAccountResponseSchema(BaseModel):
    id: int
    project_id: int
    name: str
    description: str | None = None
    is_active: bool
    created_at: datetime
    revoked_at: datetime | None = None

    model_config = {"from_attributes": True}


MAX_TOKEN_SCOPES = 128


class TokenCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    scopes: list[str] = Field(min_length=1, max_length=MAX_TOKEN_SCOPES)
    project_id: int | None = None
    ttl_seconds: int | None = Field(default=None, ge=60, le=31_536_000)


class AccessTokenResponseSchema(BaseModel):
    id: int
    name: str
    token_prefix: str
    principal_kind: PrincipalKind
    user_id: int | None = None
    service_account_id: int | None = None
    project_id: int | None = None
    scopes: list[str]
    expires_at: datetime | None = None
    revoked_at: datetime | None = None
    last_used_at: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class AccessTokenWithSecretSchema(AccessTokenResponseSchema):
    token: str  # shown once at issuance


# --- Helpers -------------------------------------------------------------------------------------


def _load_project(db: Session, project_id: int) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def _require_project_manager(db: Session, principal: Principal, project_id: int) -> Project:
    project = _load_project(db, project_id)
    if not can_manage_project(db, principal, project_id):
        raise HTTPException(status_code=403, detail="Not enough permissions to manage this project")
    return project


def _group_of_organization(db: Session, org_id: int, group_id: int | None) -> int | None:
    """``group_id`` when it is a group of organization ``org_id`` (a project never crosses organizations)."""
    if group_id is None:
        return None
    group = db.get(Group, group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="Group not found")
    if group.organization_id != org_id:
        raise HTTPException(status_code=422, detail="The group belongs to another organization")
    return group.id


# --- Organizations -------------------------------------------------------------------------------


@router.post("/organizations", response_model=OrgResponseSchema, status_code=201)
def create_organization(
    data: OrgCreateSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    org = Organization(
        slug=data.slug,
        name=data.name,
        owner_id=current_user.id,
        storage_soft_quota_bytes=data.storage_soft_quota_bytes,
        storage_hard_quota_bytes=data.storage_hard_quota_bytes,
    )
    db.add(org)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail=f"Organization '{data.slug}' already exists")
    db.refresh(org)
    return OrgResponseSchema.model_validate(org)


@router.get("/organizations", response_model=list[OrgResponseSchema])
def list_organizations(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Organizations the user owns, or reaches through a project or a group (every one for an admin)."""
    return [OrgResponseSchema.model_validate(o) for o in visible_organizations(db, current_user)]


@router.get("/organizations/{org_id}/overview")
def get_organization_overview(
    org_id: int,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> dict:
    """The organization dashboard: groups -> projects with members, nodes, jobs, spend and budgets."""
    org = load_organization(db, org_id)
    if not any(o.id == org.id for o in visible_organizations(db, current_user)):
        raise HTTPException(status_code=404, detail="Organization not found")
    return organization_overview(db, current_user, org)


def _validate_quota_pair(soft: int | None, hard: int | None) -> None:
    if soft is not None and hard is not None and soft > hard:
        raise HTTPException(
            status_code=422,
            detail="storage_soft_quota_bytes must be <= storage_hard_quota_bytes",
        )


@router.patch("/organizations/{org_id}/quota", response_model=OrgResponseSchema)
def update_organization_storage_quota(
    org_id: int,
    data: StorageQuotaUpdateSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Set or clear soft/hard storage quotas for an organization."""
    org = require_organization_manager(db, current_user, org_id)
    _validate_quota_pair(data.storage_soft_quota_bytes, data.storage_hard_quota_bytes)
    org.storage_soft_quota_bytes = data.storage_soft_quota_bytes
    org.storage_hard_quota_bytes = data.storage_hard_quota_bytes
    db.commit()
    db.refresh(org)
    return OrgResponseSchema.model_validate(org)


# --- Projects & Memberships ----------------------------------------------------------------------


@router.post("/organizations/{org_id}/projects", response_model=ProjectResponseSchema, status_code=201)
def create_project(
    org_id: int,
    data: ProjectCreateSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    org = require_organization_manager(db, current_user, org_id)
    project = Project(
        organization_id=org.id,
        group_id=_group_of_organization(db, org.id, data.group_id),
        slug=data.slug,
        name=data.name,
        description=data.description,
        owner_id=current_user.id,
        max_priority=data.max_priority,
        max_guest_tasks=data.max_guest_tasks,
        storage_soft_quota_bytes=data.storage_soft_quota_bytes,
        storage_hard_quota_bytes=data.storage_hard_quota_bytes,
    )
    db.add(project)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail=f"Project '{data.slug}' already exists in this organization")
    db.add(ProjectMember(project_id=project.id, user_id=current_user.id, role=ProjectRole.OWNER))
    db.commit()
    db.refresh(project)
    return ProjectResponseSchema.model_validate(project)


@router.get("/projects", response_model=list[ProjectResponseSchema])
def list_projects(
    principal: Principal = Depends(require_principal("projects:read")),
    db: Session = Depends(get_db),
):
    if principal.project_id is not None:
        proj = db.get(Project, principal.project_id)
        return [ProjectResponseSchema.model_validate(proj)] if proj else []
    assert principal.user is not None
    ids = readable_project_ids(db, principal.user)
    if not ids:
        return []
    projects = db.query(Project).filter(Project.id.in_(ids)).order_by(Project.id).all()
    return [ProjectResponseSchema.model_validate(p) for p in projects]


@router.get("/projects/{project_id}", response_model=ProjectResponseSchema)
def get_project(
    project_id: int,
    principal: Principal = Depends(require_principal("projects:read")),
    db: Session = Depends(get_db),
):
    project = _load_project(db, project_id)
    if not can_read_project(db, principal, project_id):
        raise HTTPException(status_code=403, detail="Not enough permissions")
    return ProjectResponseSchema.model_validate(project)


@router.patch("/projects/{project_id}/quota", response_model=ProjectResponseSchema)
def update_project_storage_quota(
    project_id: int,
    data: StorageQuotaUpdateSchema,
    principal: Principal = Depends(require_principal("projects:manage")),
    db: Session = Depends(get_db),
):
    """Set or clear soft/hard storage quotas for a project."""
    project = _require_project_manager(db, principal, project_id)
    _validate_quota_pair(data.storage_soft_quota_bytes, data.storage_hard_quota_bytes)
    project.storage_soft_quota_bytes = data.storage_soft_quota_bytes
    project.storage_hard_quota_bytes = data.storage_hard_quota_bytes
    db.commit()
    db.refresh(project)
    return ProjectResponseSchema.model_validate(project)


@router.put("/projects/{project_id}/group", response_model=ProjectResponseSchema)
def move_project_to_group(
    project_id: int,
    data: ProjectGroupSchema,
    principal: Principal = Depends(require_principal("projects:manage")),
    db: Session = Depends(get_db),
):
    """Put a project into a group of its organization, or take it out (``group_id: null``)."""
    from xgpu.audit.service import record_audit

    project = _load_project(db, project_id)
    if not (
        can_manage_project(db, principal, project_id)
        or (principal.project_id is None and can_manage_organization(principal.user, project.organization))
    ):
        raise HTTPException(status_code=403, detail="Not enough permissions to manage this project")
    before = project.group_id
    project.group_id = _group_of_organization(db, project.organization_id, data.group_id)
    record_audit(
        db,
        actor=principal,
        action="project.group.changed",
        resource_type="project",
        resource_id=project.id,
        project_id=project.id,
        before={"group_id": before},
        after={"group_id": project.group_id},
    )
    db.commit()
    db.refresh(project)
    return ProjectResponseSchema.model_validate(project)


@router.get("/projects/{project_id}/members", response_model=list[ProjectMemberResponseSchema])
def list_project_members(
    project_id: int,
    principal: Principal = Depends(require_principal("projects:read")),
    db: Session = Depends(get_db),
):
    _load_project(db, project_id)
    if not can_read_project(db, principal, project_id):
        raise HTTPException(status_code=403, detail="Not enough permissions")
    members = db.query(ProjectMember).filter(ProjectMember.project_id == project_id).order_by(ProjectMember.id).all()
    return [ProjectMemberResponseSchema.model_validate(m) for m in members]


@router.post("/projects/{project_id}/members", response_model=ProjectMemberResponseSchema, status_code=201)
def add_or_update_project_member(
    project_id: int,
    data: ProjectMemberUpsertSchema,
    principal: Principal = Depends(require_principal("projects:manage")),
    db: Session = Depends(get_db),
):
    from xgpu.audit.service import record_audit

    _require_project_manager(db, principal, project_id)
    if db.get(User, data.user_id) is None:
        raise HTTPException(status_code=404, detail="User not found")
    existing = project_member(db, project_id, data.user_id)
    if existing is not None:
        prev_role = existing.role.value
        existing.role = data.role
        record_audit(
            db,
            actor=principal,
            action="project.member.updated",
            resource_type="project_member",
            resource_id=existing.id,
            project_id=project_id,
            before={"user_id": data.user_id, "role": prev_role},
            after={"user_id": data.user_id, "role": data.role.value},
        )
        db.commit()
        db.refresh(existing)
        return ProjectMemberResponseSchema.model_validate(existing)
    member = ProjectMember(project_id=project_id, user_id=data.user_id, role=data.role)
    db.add(member)
    db.flush()
    record_audit(
        db,
        actor=principal,
        action="project.member.added",
        resource_type="project_member",
        resource_id=member.id,
        project_id=project_id,
        after={"user_id": data.user_id, "role": data.role.value},
    )
    db.commit()
    db.refresh(member)
    return ProjectMemberResponseSchema.model_validate(member)


@router.delete("/projects/{project_id}/members/{user_id}")
def remove_project_member(
    project_id: int,
    user_id: int,
    principal: Principal = Depends(require_principal("projects:manage")),
    db: Session = Depends(get_db),
):
    """Remove a user from a project and immediately revoke their project-scoped access tokens (G01)."""
    from xgpu.audit.service import record_audit

    _require_project_manager(db, principal, project_id)
    member = project_member(db, project_id, user_id)
    if member is None:
        raise HTTPException(status_code=404, detail="Project member not found")
    if member.role == ProjectRole.OWNER:
        other_owners = (
            db.query(ProjectMember)
            .filter(
                ProjectMember.project_id == project_id,
                ProjectMember.role == ProjectRole.OWNER,
                ProjectMember.user_id != user_id,
            )
            .count()
        )
        if other_owners == 0:
            raise HTTPException(status_code=409, detail="Cannot remove the last project owner; transfer ownership first")
    prev_role = member.role.value
    member_id = member.id
    db.delete(member)
    revoked_tokens = revoke_user_project_tokens(db, project_id=project_id, user_id=user_id)
    record_audit(
        db,
        actor=principal,
        action="project.member.removed",
        resource_type="project_member",
        resource_id=member_id,
        project_id=project_id,
        before={"user_id": user_id, "role": prev_role},
        after={"revoked_tokens": revoked_tokens},
    )
    db.commit()
    return {"message": "Member removed", "revoked_tokens": revoked_tokens}


# --- Service Accounts (G03) ----------------------------------------------------------------------


@router.post("/projects/{project_id}/service-accounts", response_model=ServiceAccountResponseSchema, status_code=201)
def create_service_account(
    project_id: int,
    data: ServiceAccountCreateSchema,
    principal: Principal = Depends(require_principal("service_accounts:manage")),
    db: Session = Depends(get_db),
):
    from xgpu.audit.service import record_audit

    _require_project_manager(db, principal, project_id)
    sa = ServiceAccount(
        project_id=project_id,
        created_by_user_id=principal.user_id,
        name=data.name,
        description=data.description,
    )
    db.add(sa)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail=f"Service account '{data.name}' already exists in this project")
    record_audit(
        db,
        actor=principal,
        action="service_account.created",
        resource_type="service_account",
        resource_id=sa.id,
        project_id=project_id,
        after={"name": sa.name},
    )
    db.commit()
    db.refresh(sa)
    return ServiceAccountResponseSchema.model_validate(sa)


@router.get("/projects/{project_id}/service-accounts", response_model=list[ServiceAccountResponseSchema])
def list_service_accounts(
    project_id: int,
    principal: Principal = Depends(require_principal("projects:read")),
    db: Session = Depends(get_db),
):
    _load_project(db, project_id)
    if not can_read_project(db, principal, project_id):
        raise HTTPException(status_code=403, detail="Not enough permissions")
    rows = db.query(ServiceAccount).filter(ServiceAccount.project_id == project_id).order_by(ServiceAccount.id).all()
    return [ServiceAccountResponseSchema.model_validate(sa) for sa in rows]


@router.post(
    "/projects/{project_id}/service-accounts/{sa_id}/tokens",
    response_model=AccessTokenWithSecretSchema,
    status_code=201,
)
def create_service_account_token(
    project_id: int,
    sa_id: int,
    data: TokenCreateSchema,
    principal: Principal = Depends(require_principal("service_accounts:manage")),
    db: Session = Depends(get_db),
):
    from xgpu.audit.service import record_audit

    _require_project_manager(db, principal, project_id)
    sa = db.query(ServiceAccount).filter(ServiceAccount.id == sa_id, ServiceAccount.project_id == project_id).first()
    if sa is None or not sa.is_active:
        raise HTTPException(status_code=404, detail="Service account not found")
    if "admin:users" in data.scopes:
        raise HTTPException(status_code=403, detail="Service accounts cannot be granted admin:users scope")
    try:
        record, secret = issue_access_token(
            db,
            name=data.name,
            principal_kind=PrincipalKind.SERVICE_ACCOUNT,
            scopes=data.scopes,
            service_account_id=sa.id,
            project_id=project_id,
            ttl_seconds=data.ttl_seconds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    record_audit(
        db,
        actor=principal,
        action="token.issued",
        resource_type="access_token",
        resource_id=record.id,
        project_id=project_id,
        after={"name": record.name, "kind": record.principal_kind.value, "scopes": record.scopes},
        secret_values=(secret,),
    )
    db.commit()
    db.refresh(record)
    return AccessTokenWithSecretSchema(**AccessTokenResponseSchema.model_validate(record).model_dump(), token=secret)


@router.delete("/projects/{project_id}/service-accounts/{sa_id}")
def revoke_service_account(
    project_id: int,
    sa_id: int,
    principal: Principal = Depends(require_principal("service_accounts:manage")),
    db: Session = Depends(get_db),
):
    from xgpu.audit.service import record_audit

    _require_project_manager(db, principal, project_id)
    sa = db.query(ServiceAccount).filter(ServiceAccount.id == sa_id, ServiceAccount.project_id == project_id).first()
    if sa is None:
        raise HTTPException(status_code=404, detail="Service account not found")
    now = utcnow()
    sa.is_active = False
    sa.revoked_at = now
    db.query(AccessToken).filter(
        AccessToken.service_account_id == sa.id, AccessToken.revoked_at.is_(None)
    ).update({"revoked_at": now}, synchronize_session=False)
    record_audit(
        db,
        actor=principal,
        action="service_account.revoked",
        resource_type="service_account",
        resource_id=sa.id,
        project_id=project_id,
        before={"name": sa.name, "is_active": True},
        after={"is_active": False},
    )
    db.commit()
    return {"message": "Service account revoked"}


# --- Personal Access Tokens (PATs, G03) ----------------------------------------------------------


@router.post("/tokens/pat", response_model=AccessTokenWithSecretSchema, status_code=201)
def create_personal_access_token(
    data: TokenCreateSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    from xgpu.audit.service import record_audit

    if "admin:users" in data.scopes and not current_user.is_admin:
        raise HTTPException(status_code=403, detail="Only admins may mint tokens with admin:users scope")
    if data.project_id is not None and not current_user.is_admin:
        if project_member(db, data.project_id, current_user.id) is None:
            raise HTTPException(status_code=403, detail="Not a member of the requested project")
    try:
        record, secret = issue_access_token(
            db,
            name=data.name,
            principal_kind=PrincipalKind.PAT,
            scopes=data.scopes,
            user_id=current_user.id,
            project_id=data.project_id,
            ttl_seconds=data.ttl_seconds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    record_audit(
        db,
        actor=current_user,
        action="token.issued",
        resource_type="access_token",
        resource_id=record.id,
        project_id=data.project_id,
        after={"name": record.name, "kind": record.principal_kind.value, "scopes": record.scopes},
        secret_values=(secret,),
    )
    db.commit()
    db.refresh(record)
    return AccessTokenWithSecretSchema(**AccessTokenResponseSchema.model_validate(record).model_dump(), token=secret)


@router.get("/tokens/pat", response_model=list[AccessTokenResponseSchema])
def list_personal_access_tokens(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(AccessToken)
        .filter(AccessToken.user_id == current_user.id, AccessToken.principal_kind == PrincipalKind.PAT)
        .order_by(AccessToken.id)
        .all()
    )
    return [AccessTokenResponseSchema.model_validate(r) for r in rows]


@router.delete("/tokens/{token_id}")
def revoke_token_by_id(
    token_id: int,
    principal: Principal = Depends(get_current_principal),
    db: Session = Depends(get_db),
):
    """Immediately revoke a PAT or ServiceAccount token."""
    from xgpu.audit.service import record_audit

    record = db.get(AccessToken, token_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Access token not found")
    if record.principal_kind == PrincipalKind.SERVICE_ACCOUNT:
        if record.project_id is None or not can_manage_project(db, principal, record.project_id):
            raise HTTPException(status_code=403, detail="Not enough permissions")
    else:
        if not principal.is_admin and record.user_id != principal.user_id:
            raise HTTPException(status_code=403, detail="Not enough permissions")
    revoke_access_token(db, record)
    record_audit(
        db,
        actor=principal,
        action="token.revoked",
        resource_type="access_token",
        resource_id=record.id,
        project_id=record.project_id,
        before={"name": record.name, "kind": record.principal_kind.value},
    )
    db.commit()
    return {"message": "Access token revoked"}
