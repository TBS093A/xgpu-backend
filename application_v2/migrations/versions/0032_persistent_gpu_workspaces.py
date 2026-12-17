"""Persistent PostgreSQL tables for interactive GPU Workspaces.

Revision ID: 0032
Revises: 0031
Create Date: 2026-12-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0032"
down_revision = "0031"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workspace_sessions",
        sa.Column("workspace_id", sa.String(length=64), primary_key=True),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("owner_user_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("gpu_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("home_volume_id", sa.String(length=128), nullable=False),
        sa.Column("proxy_path", sa.String(length=256), nullable=False),
        sa.Column("proxy_auth_token", sa.String(length=128), nullable=False),
        sa.Column("idle_timeout_seconds", sa.Integer(), nullable=False, server_default="1800"),
        sa.Column("state", sa.String(length=32), nullable=False, server_default="RUNNING"),
        sa.Column("last_activity_at", sa.DateTime(), nullable=False),
        sa.Column("gpu_allocated", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_workspace_sessions_project_id", "workspace_sessions", ["project_id"])
    op.create_index("ix_workspace_sessions_owner_user_id", "workspace_sessions", ["owner_user_id"])
    op.create_index("ix_workspace_sessions_home_volume_id", "workspace_sessions", ["home_volume_id"])
    op.create_index("ix_workspace_sessions_state", "workspace_sessions", ["state"])

    op.create_table(
        "workspace_volume_files",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("home_volume_id", sa.String(length=128), nullable=False),
        sa.Column("path", sa.String(length=512), nullable=False),
        sa.Column("content", sa.Text(), nullable=False, server_default=""),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("home_volume_id", "path", name="uq_workspace_volume_file"),
    )
    op.create_index("ix_workspace_volume_files_home_volume_id", "workspace_volume_files", ["home_volume_id"])


def downgrade() -> None:
    op.drop_index("ix_workspace_volume_files_home_volume_id", table_name="workspace_volume_files")
    op.drop_table("workspace_volume_files")
    op.drop_index("ix_workspace_sessions_state", table_name="workspace_sessions")
    op.drop_index("ix_workspace_sessions_home_volume_id", table_name="workspace_sessions")
    op.drop_index("ix_workspace_sessions_owner_user_id", table_name="workspace_sessions")
    op.drop_index("ix_workspace_sessions_project_id", table_name="workspace_sessions")
    op.drop_table("workspace_sessions")
