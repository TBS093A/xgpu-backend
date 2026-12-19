"""Add server network interface discovery, NAT public IP, and preferred subnet columns.

Revision ID: 0035
Revises: 0034
Create Date: 2026-12-19
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0035"
down_revision = "0034"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("servers", sa.Column("network_interfaces", sa.JSON(), nullable=True))
    op.add_column("servers", sa.Column("public_ip", sa.String(length=64), nullable=True))
    op.add_column("servers", sa.Column("preferred_subnet", sa.String(length=64), nullable=True))


def downgrade() -> None:
    op.drop_column("servers", "preferred_subnet")
    op.drop_column("servers", "public_ip")
    op.drop_column("servers", "network_interfaces")
