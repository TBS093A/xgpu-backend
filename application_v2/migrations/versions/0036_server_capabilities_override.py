"""Add agent-reported and operator-override capability columns to servers.

Revision ID: 0036
Revises: 0035
Create Date: 2026-12-21
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0036"
down_revision = "0035"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("servers", sa.Column("reported_capabilities", sa.JSON(), nullable=True))
    op.add_column("servers", sa.Column("capabilities_override", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("servers", "capabilities_override")
    op.drop_column("servers", "reported_capabilities")
