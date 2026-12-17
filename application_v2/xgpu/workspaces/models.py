"""PostgreSQL models for persistent interactive GPU Workspaces (Stage F1: X02)."""

from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text, UniqueConstraint

from xgpu.clock import utcnow
from xgpu.db import Base


class WorkspaceSessionRow(Base):
    __tablename__ = "workspace_sessions"

    workspace_id = Column(String(64), primary_key=True)
    project_id = Column(Integer, nullable=False, index=True)
    owner_user_id = Column(Integer, nullable=False, index=True)
    kind = Column(String(32), nullable=False)
    gpu_count = Column(Integer, nullable=False, default=1)
    home_volume_id = Column(String(128), nullable=False, index=True)
    proxy_path = Column(String(256), nullable=False)
    proxy_auth_token = Column(String(128), nullable=False)
    idle_timeout_seconds = Column(Integer, nullable=False, default=1800)
    state = Column(String(32), nullable=False, default="RUNNING", index=True)
    last_activity_at = Column(DateTime, nullable=False, default=utcnow)
    gpu_allocated = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)


class WorkspaceVolumeFileRow(Base):
    __tablename__ = "workspace_volume_files"
    __table_args__ = (UniqueConstraint("home_volume_id", "path", name="uq_workspace_volume_file"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    home_volume_id = Column(String(128), nullable=False, index=True)
    path = Column(String(512), nullable=False)
    content = Column(Text, nullable=False, default="")
    updated_at = Column(DateTime, nullable=False, default=utcnow)
