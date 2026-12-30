"""Agent-side inference relay endpoints (long-poll claim, SSE chunk push, response submit)."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from xgpu.auth.deps import get_current_server
from xgpu.clock import utcnow
from xgpu.compute.models import Server
from xgpu.db import get_db
from xgpu.endpoints import service
from xgpu.endpoints.api_schemas import (
    POLL_SECONDS,
    AnswersSchema,
    ClaimSchema,
    StreamChunkSchema,
)
from xgpu.jobs import service as jobs
from xgpu.jobs.domain import ATTEMPT_ACTIVE

agent_router = APIRouter(prefix="/agent/v1", tags=["agent"])


def _replica_attempt(db: Session, server: Server, attempt_id: int):
    attempt = jobs.lock_attempt(db, attempt_id)
    if attempt is None or attempt.server_id != server.id:
        raise HTTPException(status_code=404, detail="Attempt not found")
    return attempt


@agent_router.post("/attempts/{attempt_id}/requests")
def claim(
    attempt_id: int,
    data: ClaimSchema,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    """Long poll: the oldest pending requests of the replica's endpoint, as soon as there are any.
    ``stop`` tells the agent the attempt ended (replica cancelled), and ``cancelled_request_ids``
    propagates client-side SSE disconnects to the running worker."""
    deadline = time.monotonic() + data.wait_seconds
    while True:
        attempt = _replica_attempt(db, server, attempt_id)
        if attempt.status not in ATTEMPT_ACTIVE:
            db.rollback()
            return {"requests": [], "cancelled_request_ids": [], "stop": True}
        found = service.claim_requests(db, attempt, data.limit, utcnow())
        payload = [{"id": request.id, "input": request.input} for request in found]
        cancelled = service.cancelled_requests_for_attempt(db, attempt.id)
        db.commit()
        if payload or cancelled or time.monotonic() >= deadline:
            return {"requests": payload, "cancelled_request_ids": cancelled, "stop": False}
        time.sleep(POLL_SECONDS)


@agent_router.post("/attempts/{attempt_id}/chunks")
def stream_chunks(
    attempt_id: int,
    data: StreamChunkSchema,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    """Push incremental generated tokens for a claimed streaming request (SSE)."""
    attempt = _replica_attempt(db, server, attempt_id)
    ok = service.append_stream_chunks(
        db,
        attempt,
        data.request_id,
        data.tokens,
        done=data.done,
        error=data.error,
        now=utcnow(),
    )
    cancelled = service.cancelled_requests_for_attempt(db, attempt.id)
    db.commit()
    return {"accepted": ok, "cancelled": not ok, "cancelled_request_ids": cancelled}


@agent_router.post("/attempts/{attempt_id}/responses")
def answer(
    attempt_id: int,
    data: AnswersSchema,
    server: Server = Depends(get_current_server),
    db: Session = Depends(get_db),
):
    attempt = _replica_attempt(db, server, attempt_id)
    now = utcnow()
    accepted = [
        a.id
        for a in data.answers
        if service.answer_request(db, attempt, a.id, a.output, a.error, now)
    ]
    db.commit()
    return {"accepted": accepted}
