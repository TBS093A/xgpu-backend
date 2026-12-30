"""The live view of nodes: active workloads, latest heartbeat sample, and agent update availability."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from collections.abc import Iterable

from sqlalchemy.orm import Session

from xgpu.compute.models import Server
from xgpu.compute.schemas import ActiveWorkloadSchema, ServerResponseSchema
from xgpu.config import get_settings
from xgpu.jobs.domain import ATTEMPT_ACTIVE
from xgpu.jobs.models import Attempt, Job, Task

_RELEASE_CACHE_TTL = 600.0
_RELEASE_ERROR_TTL = 30.0
_release_lock = threading.Lock()
# (expires_at, tag, commit_sha)
_release_cache: tuple[float, str | None, str | None] | None = None
_desktop_release_cache: tuple[float, str | None] | None = None
_SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$", re.IGNORECASE)


def parse_semver(raw: str | None) -> tuple[int, int, int] | None:
    if not raw:
        return None
    m = _SEMVER_RE.search(str(raw))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def is_newer_agent_version(current: str | None, latest: str | None, latest_sha: str | None = None) -> bool:
    if not latest:
        return False
    cur = (current or "").strip()
    if not cur:
        return True
    cur_t = parse_semver(cur)
    lat_t = parse_semver(latest)
    if cur_t is not None and lat_t is not None:
        return lat_t > cur_t
    if _SHA_RE.match(cur):
        if latest_sha:
            return not latest_sha.lower().startswith(cur.lower()) and not cur.lower().startswith(latest_sha.lower())
        return lat_t is not None
    return False


def is_newer_desktop_version(current: str | None, latest: str | None) -> bool:
    """Return True iff the node reports a desktop version and ``latest`` is strictly newer."""
    if not latest:
        return False
    cur = (current or "").strip()
    if not cur:
        return False
    cur_t = parse_semver(cur)
    lat_t = parse_semver(latest)
    if cur_t is not None and lat_t is not None:
        return lat_t > cur_t
    return False


def _github_get_json(url: str, token: str | None) -> dict:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "xgpu-backend"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=4) as resp:
        return json.loads(resp.read())


def get_latest_agent_release() -> tuple[str | None, str | None]:
    """Return ``(tag, commit_sha)`` for the latest published xgpu-agent GitHub Release (10-min cache)."""
    global _release_cache
    settings = get_settings()
    if settings.latest_agent_version:
        return settings.latest_agent_version.strip(), None
    if settings.storage_backend == "fake":
        return None, None
    now = time.monotonic()
    with _release_lock:
        cached = _release_cache
        if cached is not None and now < cached[0]:
            return cached[1], cached[2]
    tag: str | None = None
    commit_sha: str | None = None
    ok = False
    try:
        data = _github_get_json("https://api.github.com/repos/TBS093A/xgpu-agent/releases/latest", settings.github_token)
        raw_tag = str(data.get("tag_name") or "").strip()
        if raw_tag:
            tag = raw_tag
            ok = True
            try:
                commit_data = _github_get_json(
                    f"https://api.github.com/repos/TBS093A/xgpu-agent/commits/{raw_tag}",
                    settings.github_token,
                )
                sha = str(commit_data.get("sha") or "").strip()
                if sha:
                    commit_sha = sha
            except Exception:
                commit_sha = None
    except Exception:
        tag = None
        commit_sha = None
    with _release_lock:
        if ok:
            _release_cache = (now + _RELEASE_CACHE_TTL, tag, commit_sha)
        else:
            prev_tag = cached[1] if cached is not None else None
            prev_sha = cached[2] if cached is not None else None
            _release_cache = (now + _RELEASE_ERROR_TTL, prev_tag, prev_sha)
            return prev_tag, prev_sha
    return tag, commit_sha


def get_latest_desktop_version() -> str | None:
    """Return latest published XGPU Desktop release tag (10-min cache, 30s negative retry)."""
    global _desktop_release_cache
    settings = get_settings()
    if settings.latest_desktop_version:
        return settings.latest_desktop_version.strip()
    if settings.storage_backend == "fake":
        return None
    now = time.monotonic()
    with _release_lock:
        cached = _desktop_release_cache
        if cached is not None and now < cached[0]:
            return cached[1]
    tag: str | None = None
    ok = False
    try:
        data = _github_get_json("https://api.github.com/repos/TBS093A/xgpu-desktop/releases/latest", settings.github_token)
        raw_tag = str(data.get("tag_name") or "").strip()
        if raw_tag:
            tag = raw_tag
            ok = True
    except Exception:
        tag = None
    with _release_lock:
        if ok:
            _desktop_release_cache = (now + _RELEASE_CACHE_TTL, tag)
        else:
            prev_tag = cached[1] if cached is not None else None
            _desktop_release_cache = (now + _RELEASE_ERROR_TTL, prev_tag)
            return prev_tag
    return tag


def get_latest_agent_version() -> str | None:
    """Return latest published xgpu-agent release tag."""
    return get_latest_agent_release()[0]


def active_workloads(db: Session, server_ids: Iterable[int]) -> dict[int, list[ActiveWorkloadSchema]]:
    """The attempts each of the given nodes holds now, newest first (one query for all of them)."""
    ids = list(server_ids)
    found: dict[int, list[ActiveWorkloadSchema]] = {server_id: [] for server_id in ids}
    if not ids:
        return found
    rows = (
        db.query(Attempt, Task.index, Job.id, Job.workload_type)
        .join(Task, Task.id == Attempt.task_id)
        .join(Job, Job.id == Task.job_id)
        .filter(Attempt.server_id.in_(ids), Attempt.status.in_(ATTEMPT_ACTIVE))
        .order_by(Attempt.id.desc())
        .all()
    )
    for attempt, task_index, job_id, workload_type in rows:
        found[attempt.server_id].append(
            ActiveWorkloadSchema(
                attempt_id=attempt.id,
                job_id=job_id,
                task_index=task_index,
                workload_type=workload_type,
                status=attempt.status.value,
                progress=attempt.progress or 0.0,
                allocated_gpu_uuids=list(attempt.allocated_gpu_uuids or []),
                allocated_cpu_cores=attempt.allocated_cpu_cores or 0.0,
                allocated_ram_mb=attempt.allocated_ram_mb or 0,
            )
        )
    return found


def present_servers(db: Session, servers: list[Server]) -> list[ServerResponseSchema]:
    workloads = active_workloads(db, (server.id for server in servers))
    latest, latest_sha = get_latest_agent_release()
    latest_desktop = get_latest_desktop_version()
    return [
        ServerResponseSchema.model_validate(server).model_copy(
            update={
                "active_workloads": workloads[server.id],
                "latest_agent_version": latest,
                "update_available": is_newer_agent_version(server.agent_version, latest, latest_sha=latest_sha),
                "latest_desktop_version": latest_desktop,
                "desktop_update_available": is_newer_desktop_version(server.desktop_version, latest_desktop),
            }
        )
        for server in servers
    ]


def present_server(db: Session, server: Server) -> ServerResponseSchema:
    return present_servers(db, [server])[0]
