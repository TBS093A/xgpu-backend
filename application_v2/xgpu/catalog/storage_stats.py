"""Storage usage, quotas, disk-pressure alerts, and stale/unreferenced artifact cleanup policy."""

from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.authz.policy import AI_MODELS, DATASETS, RENDERS, THREE_D_MODELS, visible
from xgpu.catalog.models import AiModel, Dataset, DatasetVersion, ThreeDModel, ThreeDRender
from xgpu.clock import utcnow
from xgpu.config import get_settings
from xgpu.errors import StorageQuotaExceededError
from xgpu.jobs.domain import JOB_TERMINAL, JobStatus
from xgpu.jobs.models import Job
from xgpu.storage.base import Storage
from xgpu.tenancy.models import Organization, Project

_CACHE_TTL_SECONDS = 15.0
_cache_lock = threading.Lock()
_sizes_cache: dict[int, tuple[float, dict[str, int]]] = {}

CLEANUP_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("orphaned_catalog", "Orphaned catalog objects"),
    ("failed_job_artifacts", "Failed / cancelled job artifacts"),
    ("stale_logs", "Stale terminal job logs"),
    ("unreferenced_other", "Other unreferenced objects"),
)
VALID_CLEANUP_CATEGORIES: frozenset[str] = frozenset(key for key, _ in CLEANUP_CATEGORIES)

_JOB_ID_IN_KEY_RE = re.compile(r"(?:^|/)(?:jobs|checks|logs)/([0-9a-f-]{8,36})(?:/|$)", re.IGNORECASE)
_CATALOG_SEGMENT_RE = re.compile(r"^\d+/(?:3d_models|renders|ai_models|datasets)/")


def invalidate_storage_cache(storage: Storage | None = None) -> None:
    """Clear cached object size snapshot after mutations (upload, delete, seal, finalize, cleanup)."""
    with _cache_lock:
        if storage is None:
            _sizes_cache.clear()
        else:
            _sizes_cache.pop(id(storage), None)


def get_object_sizes(storage: Storage) -> dict[str, int]:
    """Return ``{object_key: size_bytes}`` for the bucket with a short TTL cache to avoid N+1 S3 scans."""
    key = id(storage)
    now = time.monotonic()
    with _cache_lock:
        entry = _sizes_cache.get(key)
        if entry is not None and now - entry[0] < _CACHE_TTL_SECONDS:
            return entry[1]
    try:
        sizes = storage.sizes("")
    except Exception:
        return {}
    with _cache_lock:
        if len(_sizes_cache) > 32:
            _sizes_cache.clear()
        _sizes_cache[key] = (now, sizes)
    return sizes


def prefix_size_bytes(all_sizes: dict[str, int], prefix: str | None) -> int:
    """Sum stored bytes for all objects under ``prefix``."""
    if not prefix:
        return 0
    return sum(size for key, size in all_sizes.items() if key.startswith(prefix))


def model_3d_size_bytes(all_sizes: dict[str, int], model: Any) -> int:
    """Resolve a 3D model's stored size (from object storage when present, else its recorded size metadata)."""
    direct = all_sizes.get(model.path or "")
    preview = all_sizes.get(f"{model.storage_prefix}preview.glb") or 0
    if direct is not None:
        return direct + preview
    raw = str(getattr(model, "size", "") or "").strip()
    if raw.isdigit():
        return int(raw) + preview
    return preview


def dataset_size_bytes(all_sizes: dict[str, int], dataset: Any) -> int | None:
    """Resolve a dataset's stored size from object storage, falling back to recorded ``size_bytes``."""
    measured = prefix_size_bytes(all_sizes, getattr(dataset, "storage_prefix", None))
    if measured > 0:
        return measured
    return getattr(dataset, "size_bytes", None)


def _resolve_effective_quota(
    db: Session,
    *,
    project_id: int | None = None,
    organization_id: int | None = None,
) -> tuple[str, int | None, int | None]:
    """Resolve effective (scope, soft_limit_bytes, hard_limit_bytes): project -> organization -> global default."""
    settings = get_settings()
    if project_id is not None:
        proj = db.get(Project, project_id)
        if proj is not None:
            soft = proj.storage_soft_quota_bytes
            hard = proj.storage_hard_quota_bytes
            if soft is not None or hard is not None:
                return "project", soft, hard
            organization_id = proj.organization_id
    if organization_id is not None:
        org = db.get(Organization, organization_id)
        if org is not None and (
            org.storage_soft_quota_bytes is not None or org.storage_hard_quota_bytes is not None
        ):
            return "organization", org.storage_soft_quota_bytes, org.storage_hard_quota_bytes
    if settings.storage_default_soft_quota_bytes is not None or settings.storage_default_hard_quota_bytes is not None:
        return "global", settings.storage_default_soft_quota_bytes, settings.storage_default_hard_quota_bytes
    return "none", None, None


def compute_quota_status(
    db: Session,
    *,
    used_bytes: int,
    project_id: int | None = None,
    organization_id: int | None = None,
) -> dict[str, Any]:
    """Evaluate soft and hard storage quota status for the requested scope."""
    scope, soft, hard = _resolve_effective_quota(db, project_id=project_id, organization_id=organization_id)
    soft_pct = round((used_bytes / soft) * 100.0, 1) if soft and soft > 0 else None
    hard_pct = round((used_bytes / hard) * 100.0, 1) if hard and hard > 0 else None
    return {
        "scope": scope,
        "soft_limit_bytes": soft,
        "hard_limit_bytes": hard,
        "used_bytes": used_bytes,
        "soft_percent": soft_pct,
        "hard_percent": hard_pct,
        "soft_exceeded": bool(soft is not None and used_bytes >= soft),
        "hard_exceeded": bool(hard is not None and used_bytes >= hard),
    }


def _compute_alert(capacity: dict[str, Any] | None, quota: dict[str, Any]) -> dict[str, Any]:
    """Build disk-pressure & quota alert state (>75% warning, >85% critical by default)."""
    settings = get_settings()
    warn_pct = float(settings.storage_alert_warning_percent)
    crit_pct = float(settings.storage_alert_critical_percent)
    level = "ok"
    reasons: list[str] = []

    if capacity is not None:
        used_pct = float(capacity.get("used_percent") or 0.0)
        if used_pct >= crit_pct:
            level = "critical"
            reasons.append(
                f"Backing storage disk is at {used_pct:.1f}% (critical threshold {crit_pct:.0f}%). "
                "Clean up stale artifacts or free disk space."
            )
        elif used_pct >= warn_pct:
            level = "warning"
            reasons.append(
                f"Backing storage disk is at {used_pct:.1f}% (warning threshold {warn_pct:.0f}%)."
            )

    if quota.get("hard_exceeded"):
        level = "critical"
        reasons.append(f"Hard storage quota exceeded ({quota['scope']} scope); new uploads are blocked.")
    elif quota.get("soft_exceeded"):
        if level == "ok":
            level = "warning"
        reasons.append(f"Soft storage quota exceeded ({quota['scope']} scope).")

    return {
        "level": level,
        "warning_threshold_percent": warn_pct,
        "critical_threshold_percent": crit_pct,
        "reasons": reasons,
    }


def _add_prefixes(target: set[str], rows: list[Any], *attrs: str) -> None:
    for row in rows:
        for attr in attrs:
            val = getattr(row, attr, None)
            if val:
                target.add(val)


def _collect_referenced_prefixes(db: Session) -> tuple[set[str], set[str], dict[str, JobStatus]]:
    """Collect every live catalog prefix/key and job status map across the database."""
    live_keys: set[str] = set()
    live_prefixes: set[str] = set()

    models_3d = db.query(ThreeDModel).all()
    _add_prefixes(live_keys, models_3d, "path")
    _add_prefixes(live_prefixes, models_3d, "storage_prefix")
    _add_prefixes(live_prefixes, db.query(ThreeDRender).all(), "storage_prefix")
    _add_prefixes(live_prefixes, db.query(AiModel).all(), "storage_prefix")
    _add_prefixes(live_prefixes, db.query(Dataset).all(), "storage_prefix", "published_prefix")
    _add_prefixes(live_prefixes, db.query(DatasetVersion).all(), "published_prefix")

    job_status = {str(job_id): status for job_id, status in db.query(Job.id, Job.status).all()}
    return live_keys, live_prefixes, job_status


def _is_referenced(key: str, live_keys: set[str], live_prefixes: tuple[str, ...]) -> bool:
    return key in live_keys or any(key.startswith(prefix) for prefix in live_prefixes)


def _classify_stale_key(
    key: str,
    *,
    job_status: dict[str, JobStatus],
    include_failed_jobs: bool,
) -> str | None:
    """Return stale category for an unreferenced object key, or None if it must be kept."""
    match = _JOB_ID_IN_KEY_RE.search(key)
    if match:
        job_id = match.group(1)
        status = job_status.get(job_id)
        # Never clean keys belonging to an active/in-progress job.
        if status is not None and status not in JOB_TERMINAL:
            return None
        if "/logs/" in key or key.startswith("logs/"):
            return "stale_logs"
        if status in (JobStatus.FAILED, JobStatus.CANCELLED) or status is None:
            return "failed_job_artifacts" if include_failed_jobs else None
        # Terminal SUCCEEDED job whose outputs are no longer referenced by any catalog row
        return "orphaned_catalog" if _CATALOG_SEGMENT_RE.match(key) else "unreferenced_other"

    if _CATALOG_SEGMENT_RE.match(key):
        return "orphaned_catalog"
    return "unreferenced_other"


def _owner_prefix_for(principal: Principal) -> str | None:
    if principal.is_admin:
        return None
    return "__none__/" if principal.user_id is None else f"{principal.user_id}/"


def _load_modified_map(storage: Storage) -> dict[str, datetime]:
    try:
        return storage.last_modified("") if hasattr(storage, "last_modified") else {}
    except Exception:
        return {}


def find_stale_artifacts(
    db: Session,
    principal: Principal,
    storage: Storage,
    *,
    min_age_hours: float = 24.0,
    include_failed_jobs: bool = True,
    categories: set[str] | None = None,
    sample_limit: int = 50,
) -> dict[str, Any]:
    """Identify stale/unreferenced object storage keys eligible for cleanup (tenant-scoped)."""
    all_sizes = get_object_sizes(storage)
    modified_map = _load_modified_map(storage)
    live_keys, live_prefixes_set, job_status = _collect_referenced_prefixes(db)
    live_prefixes = tuple(sorted(live_prefixes_set))
    cutoff = utcnow() - timedelta(hours=max(0.0, float(min_age_hours)))
    allowed_cats = categories if categories is not None else VALID_CLEANUP_CATEGORIES
    owner_prefix = _owner_prefix_for(principal)

    by_category: dict[str, dict[str, Any]] = {
        cat: {"category": cat, "label": label, "count": 0, "size_bytes": 0, "sample_keys": []}
        for cat, label in CLEANUP_CATEGORIES
    }
    candidate_keys: list[str] = []
    candidate_items: list[dict[str, Any]] = []
    total_bytes = 0

    for key, size in sorted(all_sizes.items()):
        if (owner_prefix is not None and not key.startswith(owner_prefix)) or _is_referenced(
            key, live_keys, live_prefixes
        ):
            continue
        mod_at = modified_map.get(key)
        if min_age_hours > 0 and mod_at is not None and mod_at > cutoff:
            continue
        category = _classify_stale_key(key, job_status=job_status, include_failed_jobs=include_failed_jobs)
        if category is None or category not in allowed_cats:
            continue

        size_i = int(size)
        candidate_keys.append(key)
        total_bytes += size_i
        bucket = by_category[category]
        bucket["count"] += 1
        bucket["size_bytes"] += size_i
        if len(bucket["sample_keys"]) < 10:
            bucket["sample_keys"].append(key)
        if len(candidate_items) < sample_limit:
            candidate_items.append(
                {
                    "key": key,
                    "size_bytes": size_i,
                    "category": category,
                    "last_modified": mod_at.isoformat() if mod_at is not None else None,
                }
            )

    return {
        "scope": "global" if principal.is_admin else f"user:{principal.user_id}",
        "min_age_hours": float(min_age_hours),
        "include_failed_jobs": include_failed_jobs,
        "total_count": len(candidate_keys),
        "total_bytes": total_bytes,
        "categories": list(by_category.values()),
        "samples": candidate_items,
        "_keys": candidate_keys,
    }


def cleanup_stale_artifacts(
    db: Session,
    principal: Principal,
    storage: Storage,
    *,
    min_age_hours: float = 24.0,
    include_failed_jobs: bool = True,
    categories: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Delete stale/unreferenced object storage keys (or simulate when ``dry_run=True``)."""
    plan = find_stale_artifacts(
        db,
        principal,
        storage,
        min_age_hours=min_age_hours,
        include_failed_jobs=include_failed_jobs,
        categories=categories,
    )
    keys = plan.pop("_keys")
    deleted_count = 0
    reclaimed_bytes = 0
    if not dry_run and keys:
        deleted_count = storage.delete_keys(keys)
        reclaimed_bytes = plan["total_bytes"]
        invalidate_storage_cache(storage)
    return {
        "dry_run": dry_run,
        "deleted_count": deleted_count if not dry_run else 0,
        "reclaimed_bytes": reclaimed_bytes if not dry_run else 0,
        "candidate_count": plan["total_count"],
        "candidate_bytes": plan["total_bytes"],
        "categories": plan["categories"],
        "samples": plan["samples"],
    }


def enforce_storage_quota(
    db: Session,
    principal: Principal,
    storage: Storage,
    *,
    project_id: int | None = None,
    additional_bytes: int = 0,
) -> dict[str, Any]:
    """Check storage quota before accepting a new catalog write; raise 507 if hard limit would be breached."""
    all_sizes = get_object_sizes(storage)
    scope, soft, hard = _resolve_effective_quota(db, project_id=project_id)
    if soft is None and hard is None:
        return compute_quota_status(db, used_bytes=0, project_id=project_id)

    if scope == "project" and project_id is not None:
        used_bytes = _catalog_bytes_for_project(db, all_sizes, project_id)
    elif scope == "organization" and project_id is not None:
        proj = db.get(Project, project_id)
        used_bytes = _catalog_bytes_for_organization(db, all_sizes, proj.organization_id) if proj else 0
    else:
        used_bytes = sum(all_sizes.values())

    projected = used_bytes + max(0, int(additional_bytes))
    quota = compute_quota_status(db, used_bytes=projected, project_id=project_id)
    if hard is not None and projected > hard:
        raise StorageQuotaExceededError(
            f"Hard storage quota exceeded ({scope} scope: {used_bytes:,} + {additional_bytes:,} > {hard:,} bytes). "
            "Delete unused assets or run stale artifact cleanup."
        )
    return quota


def _catalog_bytes_for_project(db: Session, all_sizes: dict[str, int], project_id: int) -> int:
    m3d = db.query(ThreeDModel).filter(ThreeDModel.project_id == project_id).all()
    rnd = db.query(ThreeDRender).filter(ThreeDRender.project_id == project_id).all()
    aim = db.query(AiModel).filter(AiModel.project_id == project_id).all()
    dts = db.query(Dataset).filter(Dataset.project_id == project_id).all()
    return (
        sum(model_3d_size_bytes(all_sizes, m) for m in m3d)
        + sum(prefix_size_bytes(all_sizes, r.storage_prefix) for r in rnd)
        + sum(prefix_size_bytes(all_sizes, m.storage_prefix) for m in aim)
        + sum(int(dataset_size_bytes(all_sizes, d) or 0) for d in dts)
    )


def _catalog_bytes_for_organization(db: Session, all_sizes: dict[str, int], organization_id: int) -> int:
    project_ids = [pid for (pid,) in db.query(Project.id).filter(Project.organization_id == organization_id).all()]
    if not project_ids:
        return 0
    return sum(_catalog_bytes_for_project(db, all_sizes, pid) for pid in project_ids)


def compute_storage_stats(
    db: Session,
    principal: Principal,
    storage: Storage,
    *,
    project_id: int | None = None,
) -> dict[str, Any]:
    """Compute per-section and aggregate storage usage, quotas, alerts, and reclaimable artifact summary."""
    all_sizes = get_object_sizes(storage)
    bucket_used_bytes = sum(all_sizes.values())

    models_3d = visible(db, principal, THREE_D_MODELS, project_id=project_id).all()
    renders_3d = visible(db, principal, RENDERS, project_id=project_id).all()
    ai_models = visible(db, principal, AI_MODELS, project_id=project_id).all()
    datasets = visible(db, principal, DATASETS, project_id=project_id).all()

    models_3d_bytes = sum(model_3d_size_bytes(all_sizes, m) for m in models_3d)
    renders_3d_bytes = sum(prefix_size_bytes(all_sizes, r.storage_prefix) for r in renders_3d)
    ai_models_bytes = sum(prefix_size_bytes(all_sizes, m.storage_prefix) for m in ai_models)
    datasets_bytes = sum(int(dataset_size_bytes(all_sizes, d) or 0) for d in datasets)

    sections = {
        "models_3d": {"label": "3D Models", "count": len(models_3d), "size_bytes": models_3d_bytes},
        "renders_3d": {"label": "Renders", "count": len(renders_3d), "size_bytes": renders_3d_bytes},
        "ai_models": {"label": "AI Models", "count": len(ai_models), "size_bytes": ai_models_bytes},
        "datasets": {"label": "Datasets", "count": len(datasets), "size_bytes": datasets_bytes},
    }
    total_catalog_bytes = models_3d_bytes + renders_3d_bytes + ai_models_bytes + datasets_bytes

    cap_raw = storage.capacity() if hasattr(storage, "capacity") else None
    capacity: dict[str, Any] | None = None
    if isinstance(cap_raw, dict) and cap_raw.get("total_bytes"):
        total_b = int(cap_raw["total_bytes"])
        used_b = int(cap_raw.get("used_bytes") or 0)
        free_b = int(cap_raw.get("free_bytes") if cap_raw.get("free_bytes") is not None else max(0, total_b - used_b))
        capacity = {
            "total_bytes": total_b,
            "used_bytes": used_b,
            "free_bytes": free_b,
            "used_percent": round((used_b / total_b) * 100.0, 1) if total_b > 0 else 0.0,
            "source": str(cap_raw.get("source") or "storage"),
        }

    quota_used = total_catalog_bytes if project_id is not None else bucket_used_bytes
    quota = compute_quota_status(db, used_bytes=quota_used, project_id=project_id)
    alert = _compute_alert(capacity, quota)

    stale = find_stale_artifacts(db, principal, storage, min_age_hours=24.0, include_failed_jobs=True, sample_limit=0)

    return {
        "sections": sections,
        "total_catalog_bytes": total_catalog_bytes,
        "bucket_used_bytes": bucket_used_bytes,
        "capacity": capacity,
        "quota": quota,
        "alert": alert,
        "reclaimable_bytes": stale["total_bytes"],
        "reclaimable_count": stale["total_count"],
    }


def run_auto_retention_pass(db: Session, storage: Storage) -> dict[str, Any]:
    """Automatic storage retention pass: when disk % >= trigger, clean old stale artifacts & alert webhooks."""
    settings = get_settings()
    cap_raw = storage.capacity() if hasattr(storage, "capacity") else None
    if not isinstance(cap_raw, dict) or not cap_raw.get("total_bytes"):
        return {"ran": False, "reason": "no_capacity_info"}
    total_b = int(cap_raw["total_bytes"])
    used_b = int(cap_raw.get("used_bytes") or 0)
    used_pct = round((used_b / total_b) * 100.0, 1) if total_b > 0 else 0.0
    if used_pct < float(settings.auto_cleanup_trigger_percent):
        return {"ran": False, "used_percent": used_pct, "trigger_percent": settings.auto_cleanup_trigger_percent}

    from xgpu.identity.models import User, UserRole
    from xgpu.notifications.service import dispatch_webhook_event
    from xgpu.tenancy.models import PrincipalKind

    admin_user = db.query(User).filter(User.role.in_([UserRole.SUPER_ADMIN, UserRole.ADMIN])).first()
    sys_principal = Principal(
        kind=PrincipalKind.USER,
        actor_id="system:retention",
        scopes=frozenset({"*"}),
        user=admin_user,
    )
    # System-wide pass needs admin rights even if no admin row exists yet in minimal test DBs.
    plan = find_stale_artifacts(
        db,
        sys_principal,
        storage,
        min_age_hours=float(settings.auto_cleanup_min_age_hours),
        include_failed_jobs=True,
        categories={"stale_logs", "failed_job_artifacts", "orphaned_catalog"},
    )
    keys = plan.pop("_keys")
    deleted = storage.delete_keys(keys) if keys else 0
    if deleted > 0:
        invalidate_storage_cache(storage)

    dispatch_webhook_event(
        db,
        "storage.alert",
        {
            "title": f"xGPU Storage Auto-Retention ({used_pct:.1f}% full)",
            "message": f"Backing storage reached {used_pct:.1f}% (>= {settings.auto_cleanup_trigger_percent:.0f}%). "
            f"Auto-cleanup removed {deleted} stale object(s) ({plan['total_bytes']:,} bytes).",
            "used_percent": used_pct,
            "deleted_count": deleted,
            "reclaimed_bytes": plan["total_bytes"] if deleted else 0,
        },
    )
    return {
        "ran": True,
        "used_percent": used_pct,
        "deleted_count": deleted,
        "reclaimed_bytes": plan["total_bytes"] if deleted else 0,
    }
