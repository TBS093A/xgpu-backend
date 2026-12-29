"""REST API for managing outbound alert webhooks (Discord, Slack, HTTP + HMAC-SHA256)."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from xgpu.auth.deps import principal_user, require_principal
from xgpu.auth.principal import Principal
from xgpu.db import get_db
from xgpu.notifications.models import Webhook
from xgpu.notifications.service import (
    WEBHOOK_EVENTS_CATALOG,
    generate_signing_secret,
    send_test_webhook,
    validate_webhook_events,
    validate_webhook_kind,
    validate_webhook_url,
)
from xgpu.tenancy.service import require_project_access

router = APIRouter(tags=["webhooks"])


class WebhookCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    url: str = Field(min_length=8, max_length=1024)
    kind: str = Field(default="generic", description="generic | discord | slack")
    events: list[str] = Field(min_length=1, max_length=32)
    project_id: int | None = None
    signing_secret: str | None = Field(default=None, max_length=256, description="Optional HMAC secret (auto-generated for generic if omitted)")


class WebhookUpdateSchema(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    url: str | None = Field(default=None, min_length=8, max_length=1024)
    kind: str | None = None
    events: list[str] | None = None
    is_active: bool | None = None


class WebhookResponseSchema(BaseModel):
    id: str
    user_id: int
    project_id: int | None = None
    name: str
    url: str
    kind: str
    events: list[str]
    has_secret: bool = False
    is_active: bool
    last_status_code: int | None = None
    last_error: str | None = None
    last_triggered_at: datetime | None = None
    failure_count: int = 0
    created_at: datetime


class WebhookCreatedResponseSchema(WebhookResponseSchema):
    signing_secret: str | None = None  # returned once on creation


class WebhookEventCatalogItem(BaseModel):
    event: str
    label: str
    description: str


class WebhookTestResultSchema(BaseModel):
    ok: bool
    status_code: int | None = None
    error: str | None = None


def _present(wh: Webhook) -> WebhookResponseSchema:
    return WebhookResponseSchema(
        id=wh.id,
        user_id=wh.user_id,
        project_id=wh.project_id,
        name=wh.name,
        url=wh.url,
        kind=wh.kind,
        events=list(wh.events or []),
        has_secret=bool(wh.signing_secret),
        is_active=bool(wh.is_active),
        last_status_code=wh.last_status_code,
        last_error=wh.last_error,
        last_triggered_at=wh.last_triggered_at,
        failure_count=int(wh.failure_count or 0),
        created_at=wh.created_at,
    )


def _load_owned_webhook(db: Session, principal: Principal, webhook_id: str) -> Webhook:
    wh = db.get(Webhook, webhook_id)
    if wh is None:
        raise HTTPException(status_code=404, detail="Webhook not found")
    if not principal.is_admin and wh.user_id != principal.user_id:
        raise HTTPException(status_code=404, detail="Webhook not found")
    return wh


@router.get("/webhooks/events", response_model=list[WebhookEventCatalogItem])
def list_webhook_events(_actor: Principal = Depends(require_principal("jobs:read"))):
    return [WebhookEventCatalogItem(**item) for item in WEBHOOK_EVENTS_CATALOG]


@router.get("/webhooks", response_model=list[WebhookResponseSchema])
def list_webhooks(
    project_id: int | None = None,
    actor: Principal = Depends(require_principal("jobs:read")),
    db: Session = Depends(get_db),
):
    query = db.query(Webhook)
    if not actor.is_admin:
        query = query.filter(Webhook.user_id == actor.user_id)
    if project_id is not None:
        query = query.filter(Webhook.project_id == project_id)
    return [_present(wh) for wh in query.order_by(Webhook.created_at.desc()).all()]


@router.post("/webhooks", response_model=WebhookCreatedResponseSchema, status_code=201)
def create_webhook(
    data: WebhookCreateSchema,
    actor: Principal = Depends(require_principal("jobs:submit")),
    db: Session = Depends(get_db),
):
    user = principal_user(actor)
    target_project_id = data.project_id if data.project_id is not None else actor.project_id
    if target_project_id is not None:
        require_project_access(db, actor, target_project_id, write=True)
    url = validate_webhook_url(data.url)
    kind = validate_webhook_kind(data.kind)
    events = validate_webhook_events(data.events)
    secret = (data.signing_secret or "").strip() or (generate_signing_secret() if kind == "generic" else None)

    wh = Webhook(
        user_id=user.id,
        project_id=target_project_id,
        name=data.name.strip(),
        url=url,
        kind=kind,
        events=events,
        signing_secret=secret,
        is_active=True,
    )
    db.add(wh)
    db.commit()
    db.refresh(wh)
    return WebhookCreatedResponseSchema(**_present(wh).model_dump(), signing_secret=secret)


@router.patch("/webhooks/{webhook_id}", response_model=WebhookResponseSchema)
def update_webhook(
    webhook_id: str,
    data: WebhookUpdateSchema,
    actor: Principal = Depends(require_principal("jobs:submit")),
    db: Session = Depends(get_db),
):
    wh = _load_owned_webhook(db, actor, webhook_id)
    if data.name is not None:
        wh.name = data.name.strip()
    if data.url is not None:
        wh.url = validate_webhook_url(data.url)
    if data.kind is not None:
        wh.kind = validate_webhook_kind(data.kind)
    if data.events is not None:
        wh.events = validate_webhook_events(data.events)
    if data.is_active is not None:
        wh.is_active = data.is_active
    db.commit()
    db.refresh(wh)
    return _present(wh)


@router.delete("/webhooks/{webhook_id}", status_code=204)
def delete_webhook(
    webhook_id: str,
    actor: Principal = Depends(require_principal("jobs:submit")),
    db: Session = Depends(get_db),
):
    wh = _load_owned_webhook(db, actor, webhook_id)
    db.delete(wh)
    db.commit()
    return Response(status_code=204)


@router.post("/webhooks/{webhook_id}/test", response_model=WebhookTestResultSchema)
def test_webhook(
    webhook_id: str,
    actor: Principal = Depends(require_principal("jobs:submit")),
    db: Session = Depends(get_db),
):
    wh = _load_owned_webhook(db, actor, webhook_id)
    return WebhookTestResultSchema(**send_test_webhook(db, wh))
