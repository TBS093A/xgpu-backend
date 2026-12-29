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
_release_lock = threading.Lock()
_release_cache: tuple[float, str | None] | None = None
_SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


def parse_semver(raw: str | None) -> tuple[int, int, int] | None:
    if not raw:
        return None
    m = _SEMVER_RE.search(str(raw))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def is_newer_agent_version(current: str | None, latest: str | None) -> bool:
    if not latest:
        return False
    cur_t = parse_semver(current)
    lat_t = parse_semver(latest)
    if cur_t is not None and lat_t is not None:
        return lat_t > cur_t
    return False


def get_latest_agent_version() -> str | None:
    """Return latest published xgpu-agent release tag (env override or cached GitHub Releases check)."""
    global _release_cache
    settings = get_settings()
    if settings.latest_agent_version:
        return settings.latest_agent_version.strip()
    if settings.storage_backend == "fake":
        return None
    now = time.monotonic()
    with _release_lock:
        if _release_cache is not None and now - _release_cache[0] < _RELEASE_CACHE_TTL:
            return _release_cache[1]
    tag: str | None = None
    try:
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "xgpu-backend"}
        if settings.github_token:
            headers["Authorization"] = f"Bearer {settings.github_token}"
        req = urllib.request.Request(
            "https://api.github.com/repos/TBS093A/xgpu-agent/releases/latest",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read())
            raw_tag = str(data.get("tag_name") or "").strip()
            if raw_tag:
                tag = raw_tag
    except Exception:
        tag = None
    with _release_lock:
        _release_cache = (now, tag)
    return tag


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
    latest = get_latest_agent_version()
    return [
        ServerResponseSchema.model_validate(server).model_copy(
            update={
                "active_workloads": workloads[server.id],
                "latest_agent_version": latest,
                "update_available": is_newer_agent_version(server.agent_version, latest),
            }
        )
        for server in servers
    ]


def present_server(db: Session, server: Server) -> ServerResponseSchema:
    return present_servers(db, [server])[0]
