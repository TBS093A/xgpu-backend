"""Storage usage and capacity statistics across catalog sections (3D models, renders, AI models, datasets)."""

from __future__ import annotations

import threading
import time
from typing import Any

from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.authz.policy import AI_MODELS, DATASETS, RENDERS, THREE_D_MODELS, visible
from xgpu.storage.base import Storage

_CACHE_TTL_SECONDS = 15.0
_cache_lock = threading.Lock()
_sizes_cache: dict[int, tuple[float, dict[str, int]]] = {}


def invalidate_storage_cache(storage: Storage | None = None) -> None:
    """Clear cached object size snapshot after mutations (upload, delete, seal, finalize)."""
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


def compute_storage_stats(
    db: Session,
    principal: Principal,
    storage: Storage,
    *,
    project_id: int | None = None,
) -> dict[str, Any]:
    """Compute per-section and aggregate storage usage plus backing storage disk capacity."""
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

    return {
        "sections": sections,
        "total_catalog_bytes": total_catalog_bytes,
        "bucket_used_bytes": bucket_used_bytes,
        "capacity": capacity,
    }
