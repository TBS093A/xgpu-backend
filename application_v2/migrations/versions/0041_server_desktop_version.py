"""Add desktop_version column to servers for remote XGPU Desktop upgrade tracking.

Revision ID: 0041
Revises: 0040
Create Date: 2026-12-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0041"
down_revision = "0040"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("servers", sa.Column("desktop_version", sa.String(length=64), nullable=True))


def downgrade() -> None:
    op.drop_column("servers", "desktop_version")
