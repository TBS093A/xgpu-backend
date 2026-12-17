"""Add ai_model_pulls table to track Hugging Face model imports into the AI catalog.

Revision ID: 0033
Revises: 0032
Create Date: 2026-12-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0033"
down_revision = "0032"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ai_model_pulls",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "model_id",
            sa.Integer(),
            sa.ForeignKey("ai_models.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("repo_id", sa.String(length=255), nullable=False),
        sa.Column("revision", sa.String(length=128), nullable=False, server_default="main"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="PENDING"),
        sa.Column("files_total", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("files_done", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("bytes_downloaded", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_ai_model_pulls_model_id", "ai_model_pulls", ["model_id"])
    op.create_index("ix_ai_model_pulls_user_id", "ai_model_pulls", ["user_id"])
    op.create_index("ix_ai_model_pulls_status", "ai_model_pulls", ["status"])


def downgrade() -> None:
    op.drop_index("ix_ai_model_pulls_status", table_name="ai_model_pulls")
    op.drop_index("ix_ai_model_pulls_user_id", table_name="ai_model_pulls")
    op.drop_index("ix_ai_model_pulls_model_id", table_name="ai_model_pulls")
    op.drop_table("ai_model_pulls")
