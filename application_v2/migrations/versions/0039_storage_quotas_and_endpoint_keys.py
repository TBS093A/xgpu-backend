"""Add storage quota columns on organizations/projects and endpoint_api_keys table.

Revision ID: 0039
Revises: 0038
Create Date: 2026-12-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0039"
down_revision = "0038"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("organizations", sa.Column("storage_soft_quota_bytes", sa.BigInteger(), nullable=True))
    op.add_column("organizations", sa.Column("storage_hard_quota_bytes", sa.BigInteger(), nullable=True))
    op.add_column("projects", sa.Column("storage_soft_quota_bytes", sa.BigInteger(), nullable=True))
    op.add_column("projects", sa.Column("storage_hard_quota_bytes", sa.BigInteger(), nullable=True))

    op.create_table(
        "endpoint_api_keys",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("endpoint_id", sa.String(length=36), nullable=False),
        sa.Column("created_by_user_id", sa.Integer(), nullable=True),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("key_prefix", sa.String(length=20), nullable=False),
        sa.Column("key_hash", sa.String(length=64), nullable=False),
        sa.Column("scopes", sa.JSON(), nullable=False),
        sa.Column("rpm_limit", sa.Integer(), nullable=True),
        sa.Column("request_count", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("last_used_at", sa.DateTime(), nullable=True),
        sa.Column("expires_at", sa.DateTime(), nullable=True),
        sa.Column("revoked_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["endpoint_id"], ["inference_endpoints.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("key_hash"),
    )
    op.create_index("ix_endpoint_api_keys_endpoint_id", "endpoint_api_keys", ["endpoint_id"])
    op.create_index("ix_endpoint_api_keys_created_by_user_id", "endpoint_api_keys", ["created_by_user_id"])
    op.create_index("ix_endpoint_api_keys_key_hash", "endpoint_api_keys", ["key_hash"], unique=True)
    op.create_index("ix_endpoint_api_keys_expires_at", "endpoint_api_keys", ["expires_at"])
    op.create_index("ix_endpoint_api_keys_revoked_at", "endpoint_api_keys", ["revoked_at"])


def downgrade() -> None:
    op.drop_index("ix_endpoint_api_keys_revoked_at", table_name="endpoint_api_keys")
    op.drop_index("ix_endpoint_api_keys_expires_at", table_name="endpoint_api_keys")
    op.drop_index("ix_endpoint_api_keys_key_hash", table_name="endpoint_api_keys")
    op.drop_index("ix_endpoint_api_keys_created_by_user_id", table_name="endpoint_api_keys")
    op.drop_index("ix_endpoint_api_keys_endpoint_id", table_name="endpoint_api_keys")
    op.drop_table("endpoint_api_keys")

    op.drop_column("projects", "storage_hard_quota_bytes")
    op.drop_column("projects", "storage_soft_quota_bytes")
    op.drop_column("organizations", "storage_hard_quota_bytes")
    op.drop_column("organizations", "storage_soft_quota_bytes")
