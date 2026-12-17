"""Project quota limits may be NULL: no limit for that resource.

Each of the five limits of ``project_resource_quotas`` becomes nullable and loses its server
default, so a project admin can lift one limit (or all of them) without deleting the quota and its
count of used GPU-hours. Existing rows keep their values.

Revision ID: 0031
Revises: 0030
Create Date: 2026-12-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0031"
down_revision = "0030"
branch_labels = None
depends_on = None

_LIMITS = (
    ("max_gpus", sa.Integer(), 8),
    ("max_cpu_cores", sa.Float(), 64.0),
    ("max_ram_mb", sa.Integer(), 262144),
    ("max_concurrent_jobs", sa.Integer(), 16),
    ("max_gpu_hours", sa.Float(), 1000.0),
)


def upgrade() -> None:
    for name, type_, _default in _LIMITS:
        op.alter_column("project_resource_quotas", name, existing_type=type_, nullable=True, server_default=None)


def downgrade() -> None:
    # A lifted limit has no value to go back to: it returns to the old default.
    for name, type_, default in _LIMITS:
        quotas = sa.table("project_resource_quotas", sa.column(name, type_))
        op.execute(quotas.update().where(quotas.c[name].is_(None)).values({name: default}))
        op.alter_column(
            "project_resource_quotas", name, existing_type=type_, nullable=False, server_default=str(default)
        )
