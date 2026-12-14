"""Draining the work of one node: shared by the operator's drain/quarantine and a plugin's retire."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy.orm import Session

from xgpu.compute.models import Server
from xgpu.jobs import service as job_service
from xgpu.jobs.domain import ATTEMPT_ACTIVE
from xgpu.jobs.models import Attempt


def active_attempt_count(db: Session, server: Server) -> int:
    """How many attempts run on ``server`` right now."""
    return (
        db.query(Attempt)
        .filter(Attempt.server_id == server.id, Attempt.status.in_(list(ATTEMPT_ACTIVE)))
        .count()
    )


def drain_active_attempts(db: Session, server: Server, now: datetime, reason: str, grace_seconds: int) -> int:
    """Request graceful checkpoint preemption on every active attempt running on ``server``.

    Returns how many attempts are still winding down (0: the node runs nothing).
    """
    active = (
        db.query(Attempt)
        .filter(Attempt.server_id == server.id, Attempt.status.in_(list(ATTEMPT_ACTIVE)))
        .order_by(Attempt.id)
        .with_for_update()
        .all()
    )
    remaining = 0
    for attempt in active:
        outcome = job_service.request_graceful_preemption(db, attempt, now, reason, grace_seconds=grace_seconds)
        if outcome in ("checkpoint_requested", "already_requested"):
            remaining += 1
    return remaining
