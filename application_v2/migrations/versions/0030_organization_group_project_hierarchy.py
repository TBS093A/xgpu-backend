"""Organization -> Group -> Project: groups.organization_id and projects.group_id.

A group (a stream of work) belongs to one organization; a project may sit in one group of its own
organization. Existing groups are attached to the oldest organization their admin owns; a group whose
admin owns none stays unattached until an organization owner adopts it (``PUT /groups/{id}``).

Revision ID: 0030
Revises: 0029
Create Date: 2026-12-14
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0030"
down_revision = "0029"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "groups",
        sa.Column("organization_id", sa.Integer, sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=True),
    )
    op.create_index("ix_groups_organization_id", "groups", ["organization_id"])
    op.add_column(
        "projects",
        sa.Column("group_id", sa.Integer, sa.ForeignKey("groups.id", ondelete="SET NULL"), nullable=True),
    )
    op.create_index("ix_projects_group_id", "projects", ["group_id"])
    op.execute(
        """
        UPDATE groups SET organization_id = (
            SELECT MIN(organizations.id) FROM organizations WHERE organizations.owner_id = groups.admin_id
        )
        WHERE organization_id IS NULL
        """
    )


def downgrade() -> None:
    op.drop_index("ix_projects_group_id", table_name="projects")
    op.drop_column("projects", "group_id")
    op.drop_index("ix_groups_organization_id", table_name="groups")
    op.drop_column("groups", "organization_id")
