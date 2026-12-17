"""Add server_provisions table for remote runtime/image/tool provisioning directives.

Revision ID: 0034
Revises: 0033
Create Date: 2026-12-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0034"
down_revision = "0033"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "server_provisions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "server_id",
            sa.Integer(),
            sa.ForeignKey("servers.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("spec", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="PENDING"),
        sa.Column("log_tail", sa.Text(), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_server_provisions_server_id", "server_provisions", ["server_id"])
    op.create_index("ix_server_provisions_status", "server_provisions", ["status"])


def downgrade() -> None:
    op.drop_index("ix_server_provisions_status", table_name="server_provisions")
    op.drop_index("ix_server_provisions_server_id", table_name="server_provisions")
    op.drop_table("server_provisions")
