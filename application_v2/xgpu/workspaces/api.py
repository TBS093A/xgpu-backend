"""REST API for persistent interactive GPU Workspaces (Jupyter, VS Code, SSH via authenticated proxy)."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from xgpu.auth.deps import get_current_active_user
from xgpu.db import get_db
from xgpu.identity.models import User
from xgpu.workspaces.service import (
    SqlWorkspaceManager,
    WorkspaceKind,
    WorkspaceSecurityError,
    WorkspaceSession,
)

router = APIRouter(prefix="/workspaces", tags=["workspaces"])
_manager = SqlWorkspaceManager()


class WorkspaceCreateSchema(BaseModel):
    project_id: int = Field(ge=1)
    kind: WorkspaceKind = WorkspaceKind.JUPYTER
    gpu_count: int = Field(default=1, ge=0, le=8)
    home_volume_id: str | None = Field(default=None, max_length=128)
    idle_timeout_seconds: int = Field(default=1800, ge=60, le=86400)
    expose_public_port: bool = False


class WorkspaceResponseSchema(BaseModel):
    workspace_id: str
    project_id: int
    owner_user_id: int
    kind: str
    gpu_count: int
    home_volume_id: str
    proxy_path: str
    idle_timeout_seconds: int
    state: str
    last_activity_at: datetime
    gpu_allocated: bool


class WorkspaceCreatedSchema(WorkspaceResponseSchema):
    proxy_auth_token: str


class WorkspaceFileSchema(BaseModel):
    path: str = Field(min_length=1, max_length=512)
    content: str = Field(default="")


def _present(sess: WorkspaceSession) -> WorkspaceResponseSchema:
    return WorkspaceResponseSchema(
        workspace_id=sess.workspace_id,
        project_id=sess.project_id,
        owner_user_id=sess.owner_user_id,
        kind=sess.kind.value,
        gpu_count=sess.gpu_count,
        home_volume_id=sess.home_volume_id,
        proxy_path=sess.proxy_path,
        idle_timeout_seconds=sess.idle_timeout_seconds,
        state=sess.state.value,
        last_activity_at=sess.last_activity_at,
        gpu_allocated=sess.gpu_allocated,
    )


@router.post("", response_model=WorkspaceCreatedSchema, status_code=201)
def create_workspace(
    data: WorkspaceCreateSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    try:
        sess = _manager.launch_workspace(
            db,
            project_id=data.project_id,
            owner_user_id=current_user.id,
            kind=data.kind,
            gpu_count=data.gpu_count,
            home_volume_id=data.home_volume_id,
            idle_timeout_seconds=data.idle_timeout_seconds,
            expose_public_port=data.expose_public_port,
        )
    except WorkspaceSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    db.commit()
    return WorkspaceCreatedSchema(**_present(sess).model_dump(), proxy_auth_token=sess.proxy_auth_token)


@router.get("", response_model=list[WorkspaceResponseSchema])
def list_workspaces(
    project_id: int | None = None,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    sessions = _manager.list_workspaces(db, owner_user_id=current_user.id, project_id=project_id)
    return [_present(s) for s in sessions]


@router.post("/{workspace_id}/reconnect", response_model=WorkspaceResponseSchema)
def reconnect_workspace(
    workspace_id: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    try:
        sess = _manager.reconnect(db, workspace_id=workspace_id, owner_user_id=current_user.id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Workspace not found") from exc
    except WorkspaceSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    db.commit()
    return _present(sess)


@router.post("/{workspace_id}/terminate", response_model=WorkspaceResponseSchema)
def terminate_workspace(
    workspace_id: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    try:
        sess = _manager.terminate(db, workspace_id=workspace_id, owner_user_id=current_user.id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Workspace not found") from exc
    except WorkspaceSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    db.commit()
    return _present(sess)


@router.put("/{workspace_id}/files")
def save_workspace_file(
    workspace_id: str,
    data: WorkspaceFileSchema,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    try:
        _manager.save_file(db, workspace_id=workspace_id, owner_user_id=current_user.id, path=data.path, content=data.content)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Workspace not found") from exc
    except WorkspaceSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    db.commit()
    return {"workspace_id": workspace_id, "path": data.path, "saved": True}


@router.get("/{workspace_id}/files", response_model=WorkspaceFileSchema)
def read_workspace_file(
    workspace_id: str,
    path: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    try:
        content = _manager.read_file(db, workspace_id=workspace_id, owner_user_id=current_user.id, path=path)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Workspace or file not found") from exc
    except WorkspaceSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return WorkspaceFileSchema(path=path, content=content)
