"""Outbound webhook formatting, HMAC-SHA256 signing, SSRF validation, and delivery service."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import secrets
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from sqlalchemy.orm import Session

from xgpu.clock import utcnow
from xgpu.errors import InvalidInputError
from xgpu.notifications.models import Webhook

logger = logging.getLogger(__name__)

WEBHOOK_KINDS: frozenset[str] = frozenset({"generic", "discord", "slack"})

WEBHOOK_EVENTS_CATALOG: tuple[dict[str, str], ...] = (
    {"event": "job.succeeded", "label": "Job succeeded", "description": "Fired when a GPU job finishes successfully."},
    {"event": "job.failed", "label": "Job failed", "description": "Fired when a GPU job fails permanently."},
    {"event": "pipeline.finished", "label": "Pipeline finished", "description": "Fired when a multi-step pipeline succeeds or fails."},
    {"event": "server.offline", "label": "GPU node offline", "description": "Fired when an online GPU node misses heartbeats and goes offline."},
    {"event": "storage.alert", "label": "Storage disk/quota alert", "description": "Fired when storage disk exceeds alert threshold or auto-cleanup runs."},
)
VALID_WEBHOOK_EVENTS: frozenset[str] = frozenset(item["event"] for item in WEBHOOK_EVENTS_CATALOG)

_BLOCKED_HOSTS = frozenset({"metadata.google.internal", "169.254.169.254", "169.254.170.2"})


def validate_webhook_url(raw_url: str) -> str:
    url = str(raw_url or "").strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise InvalidInputError("Webhook URL must be a valid http:// or https:// address")
    host = parsed.hostname.lower()
    if host in _BLOCKED_HOSTS:
        raise InvalidInputError("Webhook URL host is blocked for security")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_unspecified:
            raise InvalidInputError("Webhook URL cannot target link-local or unspecified IP addresses")
    except ValueError:
        pass
    return url


def validate_webhook_kind(raw_kind: str) -> str:
    kind = str(raw_kind or "generic").strip().lower()
    if kind not in WEBHOOK_KINDS:
        raise InvalidInputError(f"Unsupported webhook kind {raw_kind!r}; expected one of {sorted(WEBHOOK_KINDS)}")
    return kind


def validate_webhook_events(events: list[str]) -> list[str]:
    cleaned: list[str] = []
    for raw in events or []:
        ev = str(raw).strip()
        if not ev:
            continue
        if ev != "*" and ev not in VALID_WEBHOOK_EVENTS:
            raise InvalidInputError(f"Unknown webhook event {ev!r}; allowed: {sorted(VALID_WEBHOOK_EVENTS)}")
        if ev not in cleaned:
            cleaned.append(ev)
    if not cleaned:
        raise InvalidInputError("At least one webhook event must be selected")
    return cleaned


def sign_payload(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def format_webhook_payload(kind: str, event: str, data: dict[str, Any]) -> dict[str, Any]:
    """Render an event into native Discord embed, Slack block, or standard xGPU JSON format."""
    title = str(data.get("title") or f"xGPU event: {event}")
    summary = str(data.get("message") or json.dumps(data, default=str)[:300])
    if kind == "discord":
        color = 0xDC2626 if ("fail" in event or "offline" in event or "alert" in event) else 0x16A34A
        fields = [
            {"name": str(k), "value": str(v)[:200], "inline": True}
            for k, v in data.items()
            if k not in {"title", "message"} and v is not None
        ][:8]
        return {
            "username": "xGPU",
            "embeds": [{"title": title, "description": summary, "color": color, "fields": fields}],
        }
    if kind == "slack":
        return {
            "text": f"*{title}*\n{summary}",
            "blocks": [
                {"type": "header", "text": {"type": "plain_text", "text": title[:150]}},
                {"type": "section", "text": {"type": "mrkdwn", "text": summary[:2500]}},
            ],
        }
    return {
        "event": event,
        "timestamp": utcnow().isoformat() + "Z",
        "data": data,
    }


def deliver_webhook_once(
    url: str,
    kind: str,
    event: str,
    data: dict[str, Any],
    *,
    signing_secret: str | None = None,
    timeout: float = 8.0,
) -> tuple[int | None, str | None]:
    """Send one HTTP POST webhook and return ``(status_code, error_message)``."""
    payload = format_webhook_payload(kind, event, data)
    body = json.dumps(payload, default=str).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "xgpu-webhooks/1.0",
        "X-XGPU-Event": event,
    }
    if signing_secret:
        headers["X-XGPU-Signature"] = sign_payload(signing_secret, body)
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), None
    except urllib.error.HTTPError as exc:
        return int(exc.code), f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return None, str(exc)[:500]


def send_test_webhook(db: Session, webhook: Webhook) -> dict[str, Any]:
    """Deliver a synchronous test ping to ``webhook`` and record its delivery status."""
    status_code, err = deliver_webhook_once(
        webhook.url,
        webhook.kind,
        "webhook.test",
        {
            "title": f"xGPU Test Ping — {webhook.name}",
            "message": "Your xGPU webhook is connected and receiving alerts.",
            "webhook_id": webhook.id,
        },
        signing_secret=webhook.signing_secret,
    )
    webhook.last_triggered_at = utcnow()
    webhook.last_status_code = status_code
    webhook.last_error = err
    if err is None and status_code is not None and 200 <= status_code < 300:
        webhook.failure_count = 0
    else:
        webhook.failure_count = int(webhook.failure_count or 0) + 1
    db.commit()
    db.refresh(webhook)
    return {
        "ok": err is None and status_code is not None and 200 <= status_code < 300,
        "status_code": status_code,
        "error": err,
    }


def _record_delivery_result(webhook_id: str, status_code: int | None, err: str | None) -> None:
    try:
        from xgpu.db import SessionLocal

        with SessionLocal() as db:
            row = db.get(Webhook, webhook_id)
            if row is None:
                return
            row.last_triggered_at = utcnow()
            row.last_status_code = status_code
            row.last_error = err
            if err is None and status_code is not None and 200 <= status_code < 300:
                row.failure_count = 0
            else:
                row.failure_count = int(row.failure_count or 0) + 1
            db.commit()
    except Exception:
        logger.debug("Could not persist webhook delivery status for %s", webhook_id, exc_info=True)


def dispatch_webhook_event(
    db: Session,
    event: str,
    data: dict[str, Any],
    *,
    user_id: int | None = None,
    project_id: int | None = None,
    async_send: bool = True,
) -> int:
    """Find matching active webhooks and deliver ``event`` (non-blocking background threads by default)."""
    query = db.query(Webhook).filter(Webhook.is_active.is_(True))
    if project_id is not None and user_id is not None:
        query = query.filter((Webhook.project_id == project_id) | (Webhook.user_id == user_id))
    elif user_id is not None:
        query = query.filter(Webhook.user_id == user_id)
    elif project_id is not None:
        query = query.filter(Webhook.project_id == project_id)

    targets = [
        (wh.id, wh.url, wh.kind, wh.signing_secret)
        for wh in query.all()
        if "*" in (wh.events or []) or event in (wh.events or [])
    ]
    if not targets:
        return 0

    def _run() -> None:
        for wh_id, url, kind, secret in targets:
            code, err = deliver_webhook_once(url, kind, event, data, signing_secret=secret)
            _record_delivery_result(wh_id, code, err)

    if async_send:
        threading.Thread(target=_run, name=f"xgpu-wh-{event}", daemon=True).start()
    else:
        _run()
    return len(targets)


def generate_signing_secret() -> str:
    return f"whsec_{secrets.token_urlsafe(24)}"
