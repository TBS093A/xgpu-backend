"""Add evaluation gate policy columns to model_families.

Revision ID: 0037
Revises: 0036
Create Date: 2026-12-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0037"
down_revision = "0036"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "model_families",
        sa.Column("require_eval_gate", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column(
        "model_families",
        sa.Column("eval_gate_rules", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("model_families", "eval_gate_rules")
    op.drop_column("model_families", "require_eval_gate")
