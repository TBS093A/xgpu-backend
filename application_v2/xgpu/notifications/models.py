"""ORM model for outbound user/project alert webhooks (Discord, Slack, generic HTTP)."""

from __future__ import annotations

import uuid

from sqlalchemy import JSON, Boolean, Column, DateTime, ForeignKey, Integer, String, Text

from xgpu.clock import utcnow
from xgpu.db import Base


class Webhook(Base):
    """Outbound notification subscription with optional HMAC-SHA256 signing secret."""

    __tablename__ = "webhooks"
    id = Column(String(36), primary_key=True, default=lambda: f"wh-{uuid.uuid4().hex[:12]}")
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    name = Column(String(128), nullable=False)
    url = Column(String(1024), nullable=False)
    kind = Column(String(32), nullable=False, default="generic")  # generic | discord | slack
    events = Column(JSON, nullable=False, default=list)
    signing_secret = Column(String(256), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    last_status_code = Column(Integer, nullable=True)
    last_error = Column(Text, nullable=True)
    last_triggered_at = Column(DateTime, nullable=True)
    failure_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, nullable=False, default=utcnow)
