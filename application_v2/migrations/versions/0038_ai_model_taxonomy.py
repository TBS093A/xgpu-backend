"""Add AI model taxonomy columns (architecture, task, tags) and backfill existing catalog models.

Revision ID: 0038
Revises: 0037
Create Date: 2026-12-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0038"
down_revision = "0037"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "ai_models",
        sa.Column("architecture", sa.String(length=32), nullable=False, server_default="OTHER"),
    )
    op.add_column(
        "ai_models",
        sa.Column("task", sa.String(length=64), nullable=False, server_default="other"),
    )
    op.add_column(
        "ai_models",
        sa.Column("tags", sa.JSON(), nullable=True),
    )
    op.create_index("ix_ai_models_architecture", "ai_models", ["architecture"])
    op.create_index("ix_ai_models_task", "ai_models", ["task"])

    # Backfill existing AI models cleanly using deterministic taxonomy rules
    from xgpu.catalog.taxonomy import classify_ai_model

    conn = op.get_bind()
    rows = conn.execute(sa.text("SELECT id, name FROM ai_models")).fetchall()
    for row_id, row_name in rows:
        arch, task = classify_ai_model(name=row_name or "")
        conn.execute(
            sa.text("UPDATE ai_models SET architecture = :arch, task = :task WHERE id = :id"),
            {"arch": arch, "task": task, "id": row_id},
        )


def downgrade() -> None:
    op.drop_index("ix_ai_models_task", table_name="ai_models")
    op.drop_index("ix_ai_models_architecture", table_name="ai_models")
    op.drop_column("ai_models", "tags")
    op.drop_column("ai_models", "task")
    op.drop_column("ai_models", "architecture")
