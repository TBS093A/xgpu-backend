"""Database-backed scoped API keys bound strictly to a single InferenceEndpoint.

Each key starts with ``xgpu_ep_``, stores only its SHA-256 hash at rest, grants strictly
``inference:invoke`` on its owning endpoint, and tracks request counts and last usage.
"""

from __future__ import annotations

import secrets
from datetime import timedelta

from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.auth.tokens import hash_token
from xgpu.clock import utcnow
from xgpu.endpoints.models import EndpointApiKey, InferenceEndpoint
from xgpu.identity.models import User
from xgpu.tenancy.models import PrincipalKind

ENDPOINT_KEY_PREFIX = "xgpu_ep_"
ENDPOINT_KEY_SCOPE = "inference:invoke"


def issue_endpoint_key(
    db: Session,
    endpoint: InferenceEndpoint,
    *,
    name: str,
    created_by_user_id: int | None = None,
    rpm_limit: int | None = None,
    ttl_seconds: int | None = None,
) -> tuple[EndpointApiKey, str]:
    """Create and persist a new scoped API key for ``endpoint``; returns ``(row, raw_secret)``."""
    raw_secret = f"{ENDPOINT_KEY_PREFIX}{secrets.token_urlsafe(32)}"
    now = utcnow()
    expires_at = now + timedelta(seconds=ttl_seconds) if ttl_seconds else None
    row = EndpointApiKey(
        endpoint_id=endpoint.id,
        created_by_user_id=created_by_user_id,
        name=name.strip(),
        key_prefix=raw_secret[:16],
        key_hash=hash_token(raw_secret),
        scopes=[ENDPOINT_KEY_SCOPE],
        rpm_limit=rpm_limit,
        expires_at=expires_at,
        created_at=now,
    )
    db.add(row)
    db.flush()
    return row, raw_secret


def rotate_endpoint_key(
    db: Session,
    existing: EndpointApiKey,
    *,
    created_by_user_id: int | None = None,
) -> tuple[EndpointApiKey, str]:
    """Revoke ``existing`` and issue a replacement key with the same endpoint & limits."""
    now = utcnow()
    existing.revoked_at = now
    ttl_seconds: int | None = None
    if existing.expires_at is not None:
        remaining = int((existing.expires_at - now).total_seconds())
        if remaining > 60:
            ttl_seconds = remaining
    return issue_endpoint_key(
        db,
        existing.endpoint,
        name=existing.name,
        created_by_user_id=created_by_user_id or existing.created_by_user_id,
        rpm_limit=existing.rpm_limit,
        ttl_seconds=ttl_seconds,
    )


def revoke_endpoint_key(db: Session, key: EndpointApiKey) -> EndpointApiKey:
    """Idempotently revoke an endpoint API key."""
    if key.revoked_at is None:
        key.revoked_at = utcnow()
    db.flush()
    return key


def verify_endpoint_api_key(db: Session, raw_token: str) -> Principal | None:
    """Resolve an ``xgpu_ep_...`` Bearer key into an endpoint-pinned Principal."""
    if not raw_token or not raw_token.startswith(ENDPOINT_KEY_PREFIX):
        return None
    row = (
        db.query(EndpointApiKey)
        .filter(EndpointApiKey.key_hash == hash_token(raw_token))
        .first()
    )
    if row is None or row.revoked_at is not None:
        return None
    now = utcnow()
    if row.expires_at is not None and row.expires_at <= now:
        return None
    endpoint = db.get(InferenceEndpoint, row.endpoint_id)
    if endpoint is None:
        return None
    owner = db.get(User, endpoint.user_id)
    if owner is None or not owner.is_active or owner.is_banned:
        return None

    row.last_used_at = now
    row.request_count = int(row.request_count or 0) + 1
    db.commit()

    scopes = frozenset(row.scopes or [ENDPOINT_KEY_SCOPE])
    return Principal(
        kind=PrincipalKind.PAT,
        actor_id=f"epk:{row.id}",
        scopes=scopes,
        user=owner,
        project_id=endpoint.project_id,
        endpoint_id=endpoint.id,
    )
