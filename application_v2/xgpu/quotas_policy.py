"""Project resource quotas (S02): the one place that decides how much a project may use.

- A quota is per Project, in concrete resources (``max_gpus``, ``max_cpu_cores``, ``max_ram_mb``,
  ``max_concurrent_jobs``, ``max_gpu_hours``), separate from monetary credits and budgets
  (``xgpu.billing``), from the guaranteed minimum (``guaranteed_min_gpus``) and from the guest-task
  limit of users (``xgpu.quotas``).
- **A project without a configured quota has no limits.** A quota exists once a project admin sets
  one (``PUT /projects/{project_id}/quotas``); nothing else creates the row.
- **Each limit may be empty (``None``): no limit for that resource.** A new quota starts with every
  limit empty, so setting one limit never brings in hidden defaults for the others, and an admin can
  lift a limit again without losing the count of used GPU-hours.
- **At submit** (``reserve_project_quota``, from ``jobs.service.submit_job``), under the quota row
  lock: the number of active jobs, the GPU-hours used, and that the job's largest gang fits the
  limits at all. The job then holds a reservation until it ends (``release_project_quota``), which
  also adds the GPU-hours it used.
- **In the scheduler** (``ProjectQuotaUsage``, from the reconciler and the placement planner): a
  gang starts only if the GPUs, CPU and RAM the project's active attempts hold, plus the gang's,
  stay within the limits. Otherwise the group waits with pending reason ``QUOTA``.
- Lowering a limit follows ``LimitReductionPolicy``: ``ALLOW_EXISTING_BLOCK_NEW`` (running work goes
  on; new work waits or is refused) or ``PREEMPT_EXCESS`` (names the newest jobs over the limit).
- ``GET/PUT /projects/{project_id}/quotas`` (``xgpu.quotas_api``) shows ``limit``, ``used`` (held by
  active attempts, and running jobs), ``reserved`` (jobs waiting to start) and ``available``.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, Column, DateTime, Enum, Float, ForeignKey, Integer, String, func
from sqlalchemy.orm import Session

from xgpu.clock import utcnow
from xgpu.db import Base
from xgpu.scheduling.resources import ResourceRequest
from xgpu.scheduling.selectors import PendingReason, PlacementDecision


class LimitReductionPolicy(str, enum.Enum):
    ALLOW_EXISTING_BLOCK_NEW = "ALLOW_EXISTING_BLOCK_NEW"
    PREEMPT_EXCESS = "PREEMPT_EXCESS"


class ProjectResourceQuota(Base):
    """Per-project resource quota limits separated from billing credits and guaranteed minimums (S02)."""

    __tablename__ = "project_resource_quotas"

    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True)
    # None: no limit for that resource
    max_gpus = Column(Integer, nullable=True)
    max_cpu_cores = Column(Float, nullable=True)
    max_ram_mb = Column(Integer, nullable=True)
    max_concurrent_jobs = Column(Integer, nullable=True)
    max_gpu_hours = Column(Float, nullable=True)
    used_gpu_hours = Column(Float, nullable=False, default=0.0)
    guaranteed_min_gpus = Column(Integer, nullable=False, default=0)
    limit_reduction_policy = Column(
        Enum(LimitReductionPolicy, name="limit_reduction_policy"),
        nullable=False,
        default=LimitReductionPolicy.ALLOW_EXISTING_BLOCK_NEW,
    )
    updated_at = Column(DateTime, nullable=False, default=utcnow)


class ProjectQuotaReservation(Base):
    """An admitted job of a project with a quota, from submit until it ends (S02).

    ``gpus``/``cpu_cores``/``ram_mb`` are the job's largest gang: what it needs at once to start.
    """

    __tablename__ = "project_quota_reservations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id = Column(String(64), nullable=False, unique=True, index=True)
    gpus = Column(Integer, nullable=False, default=0)
    cpu_cores = Column(Float, nullable=False, default=0.0)
    ram_mb = Column(Integer, nullable=False, default=0)
    is_running = Column(Boolean, nullable=False, default=False)
    active = Column(Boolean, nullable=False, default=True, index=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)
    released_at = Column(DateTime, nullable=True)


class QuotaExceededError(RuntimeError):
    """A job would exceed its project's quota at submit."""

    def __init__(self, message: str, *, resource: str) -> None:
        super().__init__(message)
        self.status_code = 429
        self.resource = resource


@dataclass(frozen=True)
class QuotaDemand:
    """Resources a gang needs at once: per-task amounts times the gang size."""

    gpus: int
    cpu_cores: float
    ram_mb: int
    estimated_gpu_hours: float = 0.0

    @classmethod
    def for_gang(
        cls,
        *,
        gang_size: int,
        gpus_per_task: int,
        cpu_per_task: float,
        ram_mb_per_task: int,
        estimated_hours: float = 0.0,
    ) -> QuotaDemand:
        size = max(1, int(gang_size))
        total_gpus = max(0, int(gpus_per_task)) * size
        return cls(
            gpus=total_gpus,
            cpu_cores=max(0.0, float(cpu_per_task)) * size,
            ram_mb=max(0, int(ram_mb_per_task)) * size,
            estimated_gpu_hours=total_gpus * max(0.0, float(estimated_hours)),
        )

    @classmethod
    def for_request(cls, req: ResourceRequest, gang_size: int) -> QuotaDemand:
        """A gang of ``gang_size`` tasks, each asking for ``req``."""
        return cls.for_gang(
            gang_size=gang_size,
            gpus_per_task=req.effective_gpu_count,
            cpu_per_task=req.cpu_cores,
            ram_mb_per_task=req.ram_mb,
        )


def configured_quota(db: Session, project_id: int, *, lock: bool = False) -> ProjectResourceQuota | None:
    """The project's quota, or None when no limits were set for it."""
    query = db.query(ProjectResourceQuota).filter(ProjectResourceQuota.project_id == project_id)
    if lock:
        query = query.with_for_update()
    return query.first()


def _get_or_create_quota_locked(db: Session, project_id: int) -> ProjectResourceQuota:
    quota = configured_quota(db, project_id, lock=True)
    if quota is None:
        quota = ProjectResourceQuota(project_id=project_id, updated_at=utcnow())
        db.add(quota)
        db.flush()
        quota = configured_quota(db, project_id, lock=True)
        assert quota is not None
    return quota


class _Unchanged(enum.Enum):
    UNCHANGED = "UNCHANGED"


UNCHANGED = _Unchanged.UNCHANGED
"""For ``update_project_quota``: leave this limit as it is (``None`` lifts it)."""


def _within(amount: float, limit: float | None, *, tolerance: float = 0.0) -> bool:
    """``amount`` fits ``limit``; an empty limit (None) fits everything."""
    return limit is None or amount <= limit + tolerance


def _aggregate_reservations(db: Session, project_id: int) -> dict[str, dict[str, float | int]]:
    """Admitted jobs, split into running (``used``) and waiting to start (``reserved``)."""
    rows = (
        db.query(
            ProjectQuotaReservation.is_running,
            func.count(ProjectQuotaReservation.id),
            func.coalesce(func.sum(ProjectQuotaReservation.gpus), 0),
            func.coalesce(func.sum(ProjectQuotaReservation.cpu_cores), 0.0),
            func.coalesce(func.sum(ProjectQuotaReservation.ram_mb), 0),
        )
        .filter(
            ProjectQuotaReservation.project_id == project_id,
            ProjectQuotaReservation.active.is_(True),
        )
        .group_by(ProjectQuotaReservation.is_running)
        .all()
    )
    used = {"jobs": 0, "gpus": 0, "cpu_cores": 0.0, "ram_mb": 0}
    reserved = {"jobs": 0, "gpus": 0, "cpu_cores": 0.0, "ram_mb": 0}
    for is_running, cnt, gpus, cpu, ram in rows:
        target = used if is_running else reserved
        target["jobs"] += int(cnt)
        target["gpus"] += int(gpus)
        target["cpu_cores"] += float(cpu)
        target["ram_mb"] += int(ram)
    return {"used": used, "reserved": reserved}


# --- at submit ----------------------------------------------------------------------------------


def reserve_project_quota(
    db: Session,
    *,
    project_id: int,
    job_id: str,
    demand: QuotaDemand,
    is_running: bool = False,
) -> ProjectQuotaReservation | None:
    """Admit a job whose largest gang needs ``demand``, under the quota row lock.

    Returns None when the project has no quota. Raises ``QuotaExceededError`` when the project
    already has ``max_concurrent_jobs`` active jobs, when the gang alone needs more than a limit
    (it could never start), or when a GPU job meets used-up GPU-hours. How much the project holds
    at once is checked when the scheduler places work (``ProjectQuotaUsage``).
    """
    quota = configured_quota(db, project_id, lock=True)
    if quota is None:
        return None
    existing = (
        db.query(ProjectQuotaReservation)
        .filter(ProjectQuotaReservation.job_id == job_id, ProjectQuotaReservation.active.is_(True))
        .first()
    )
    if existing is not None:
        return existing

    agg = _aggregate_reservations(db, project_id)
    total_jobs = int(agg["used"]["jobs"]) + int(agg["reserved"]["jobs"])
    if not _within(total_jobs + 1, quota.max_concurrent_jobs):
        raise QuotaExceededError(
            f"Project {project_id} concurrent jobs quota exceeded ({total_jobs + 1} > {quota.max_concurrent_jobs})",
            resource="concurrent_jobs",
        )
    if not _within(demand.gpus, quota.max_gpus):
        raise QuotaExceededError(
            f"Project {project_id} GPU quota exceeded: a task group needs {demand.gpus} GPUs at once "
            f"> {quota.max_gpus}",
            resource="gpus",
        )
    if not _within(demand.cpu_cores, quota.max_cpu_cores):
        raise QuotaExceededError(
            f"Project {project_id} CPU quota exceeded: a task group needs {demand.cpu_cores:.1f} cores at once "
            f"> {quota.max_cpu_cores:.1f}",
            resource="cpu_cores",
        )
    if not _within(demand.ram_mb, quota.max_ram_mb):
        raise QuotaExceededError(
            f"Project {project_id} RAM quota exceeded: a task group needs {demand.ram_mb} MiB at once "
            f"> {quota.max_ram_mb} MiB",
            resource="ram_mb",
        )
    projected_hours = quota.used_gpu_hours + demand.estimated_gpu_hours
    if (
        quota.max_gpu_hours is not None
        and demand.gpus > 0
        and (projected_hours > quota.max_gpu_hours or quota.used_gpu_hours >= quota.max_gpu_hours)
    ):
        raise QuotaExceededError(
            f"Project {project_id} GPU-hours quota exceeded ({projected_hours:.2f} of {quota.max_gpu_hours:.2f})",
            resource="gpu_hours",
        )

    res = ProjectQuotaReservation(
        project_id=project_id,
        job_id=job_id,
        gpus=demand.gpus,
        cpu_cores=demand.cpu_cores,
        ram_mb=demand.ram_mb,
        is_running=is_running,
        active=True,
        created_at=utcnow(),
    )
    db.add(res)
    db.flush()
    return res


def mark_reservation_running(db: Session, job_id: str) -> None:
    res = (
        db.query(ProjectQuotaReservation)
        .filter(ProjectQuotaReservation.job_id == job_id, ProjectQuotaReservation.active.is_(True))
        .first()
    )
    if res is not None:
        res.is_running = True


def release_project_quota(db: Session, *, job_id: str, gpu_hours_consumed: float = 0.0) -> None:
    """End a job's reservation and add the GPU-hours it used to its project."""
    res = (
        db.query(ProjectQuotaReservation)
        .filter(ProjectQuotaReservation.job_id == job_id, ProjectQuotaReservation.active.is_(True))
        .with_for_update()
        .first()
    )
    if res is None:
        return
    quota = configured_quota(db, res.project_id, lock=True)
    res.active = False
    res.released_at = utcnow()
    if quota is not None and gpu_hours_consumed > 0:
        quota.used_gpu_hours = float(quota.used_gpu_hours) + float(gpu_hours_consumed)
    db.flush()


def gpu_hours_used(attempts: Iterable[Any], now: datetime) -> float:
    """GPU-hours of ``attempts``: each one's GPUs times the time from its start to its end (or ``now``)."""
    total = 0.0
    for attempt in attempts:
        gpus = len(attempt.allocated_gpu_uuids or ())
        started = attempt.started_at
        if not gpus or started is None:
            continue
        seconds = max(0.0, ((attempt.finished_at or now) - started).total_seconds())
        total += gpus * seconds / 3600.0
    return total


# --- in the scheduler ---------------------------------------------------------------------------


def held_resources(db: Session, project_ids: Iterable[int]) -> dict[int, QuotaDemand]:
    """GPUs, CPU and RAM that the active attempts of each project's jobs hold now."""
    from xgpu.jobs.domain import ATTEMPT_ACTIVE
    from xgpu.jobs.models import Attempt, Job, Task

    ids = set(project_ids)
    if not ids:
        return {}
    rows = (
        db.query(Job.project_id, Attempt.allocated_gpu_uuids, Attempt.allocated_cpu_cores, Attempt.allocated_ram_mb)
        .join(Task, Task.job_id == Job.id)
        .join(Attempt, Attempt.task_id == Task.id)
        .filter(Job.project_id.in_(ids), Attempt.status.in_(list(ATTEMPT_ACTIVE)))
        .all()
    )
    totals: dict[int, tuple[int, float, int]] = {pid: (0, 0.0, 0) for pid in ids}
    for project_id, gpu_uuids, cpu, ram in rows:
        gpus, cores, mib = totals[project_id]
        totals[project_id] = (gpus + len(gpu_uuids or ()), cores + float(cpu or 0.0), mib + int(ram or 0))
    return {pid: QuotaDemand(gpus=g, cpu_cores=c, ram_mb=r) for pid, (g, c, r) in totals.items()}


def _limit_text(limit: float | None) -> str:
    return "no limit" if limit is None else f"{limit:g}"


class ProjectQuotaUsage:
    """What each project may still start in one scheduling pass."""

    def __init__(self, db: Session, project_ids: Iterable[int | None]) -> None:
        ids = {pid for pid in project_ids if pid is not None}
        quotas = db.query(ProjectResourceQuota).filter(ProjectResourceQuota.project_id.in_(ids)).all() if ids else []
        self.limits: dict[int, ProjectResourceQuota] = {q.project_id: q for q in quotas}
        self.held = held_resources(db, self.limits)

    def allows(self, project_id: int | None, demand: QuotaDemand) -> bool:
        quota = self.limits.get(project_id) if project_id is not None else None
        if quota is None:
            return True
        held = self.held[project_id]
        return (
            _within(held.gpus + demand.gpus, quota.max_gpus)
            and _within(held.cpu_cores + demand.cpu_cores, quota.max_cpu_cores, tolerance=1e-6)
            and _within(held.ram_mb + demand.ram_mb, quota.max_ram_mb)
        )

    def take(self, project_id: int | None, demand: QuotaDemand) -> None:
        if project_id is None or project_id not in self.limits:
            return
        held = self.held[project_id]
        self.held[project_id] = QuotaDemand(
            gpus=held.gpus + demand.gpus,
            cpu_cores=held.cpu_cores + demand.cpu_cores,
            ram_mb=held.ram_mb + demand.ram_mb,
        )

    def pending_decision(self, project_id: int | None, demand: QuotaDemand, gang_size: int) -> PlacementDecision | None:
        """A ``QUOTA`` pending decision when the gang would take the project over its quota, else None."""
        if self.allows(project_id, demand):
            return None
        quota = self.limits[project_id]
        held = self.held[project_id]
        return PlacementDecision(
            schedulable=False,
            pending_reason=PendingReason.QUOTA,
            detail=(
                f"Project {project_id} quota: holds {held.gpus}/{_limit_text(quota.max_gpus)} GPUs, "
                f"{held.cpu_cores:g}/{_limit_text(quota.max_cpu_cores)} CPU cores, "
                f"{held.ram_mb}/{_limit_text(quota.max_ram_mb)} MiB; "
                f"this group needs {demand.gpus} GPUs, {demand.cpu_cores:g} cores, {demand.ram_mb} MiB"
            ),
            quota_blocked=True,
            gang_size=gang_size,
        )


# --- changing limits and reading them -----------------------------------------------------------


def update_project_quota(  # noqa: C901
    db: Session,
    *,
    project_id: int,
    max_gpus: int | None | _Unchanged = UNCHANGED,
    max_cpu_cores: float | None | _Unchanged = UNCHANGED,
    max_ram_mb: int | None | _Unchanged = UNCHANGED,
    max_concurrent_jobs: int | None | _Unchanged = UNCHANGED,
    max_gpu_hours: float | None | _Unchanged = UNCHANGED,
    guaranteed_min_gpus: int | None = None,
    limit_reduction_policy: LimitReductionPolicy | None = None,
) -> tuple[ProjectResourceQuota, list[str]]:
    """Set the project's limits (creating its quota) and apply ``LimitReductionPolicy`` to active jobs.

    A limit left out (``UNCHANGED``) keeps its value; ``None`` lifts it (no limit for that resource).
    A new quota starts with every limit lifted.
    """
    quota = _get_or_create_quota_locked(db, project_id)
    limits = {
        "max_gpus": max_gpus,
        "max_cpu_cores": max_cpu_cores,
        "max_ram_mb": max_ram_mb,
        "max_concurrent_jobs": max_concurrent_jobs,
        "max_gpu_hours": max_gpu_hours,
    }
    for name, value in limits.items():
        if value is not UNCHANGED:
            setattr(quota, name, value)
    if guaranteed_min_gpus is not None:
        if quota.max_gpus is not None and guaranteed_min_gpus > quota.max_gpus:
            raise ValueError("guaranteed_min_gpus cannot exceed max_gpus")
        quota.guaranteed_min_gpus = guaranteed_min_gpus
    if limit_reduction_policy is not None:
        quota.limit_reduction_policy = limit_reduction_policy
    quota.updated_at = utcnow()
    db.flush()

    preempt_candidates: list[str] = []
    if quota.limit_reduction_policy == LimitReductionPolicy.PREEMPT_EXCESS:
        active_rows = (
            db.query(ProjectQuotaReservation)
            .filter(
                ProjectQuotaReservation.project_id == project_id,
                ProjectQuotaReservation.active.is_(True),
            )
            .order_by(ProjectQuotaReservation.created_at.desc(), ProjectQuotaReservation.id.desc())
            .all()
        )
        total_gpus = sum(r.gpus for r in active_rows)
        total_jobs = len(active_rows)
        for row in active_rows:
            if _within(total_gpus, quota.max_gpus) and _within(total_jobs, quota.max_concurrent_jobs):
                break
            preempt_candidates.append(row.job_id)
            total_gpus -= row.gpus
            total_jobs -= 1
    return quota, preempt_candidates


_UNLIMITED = {"gpus": None, "cpu_cores": None, "ram_mb": None, "concurrent_jobs": None, "gpu_hours": None}


def quota_summary(db: Session, project_id: int) -> dict[str, Any]:
    """Limits, use and what is left. Without a configured quota, ``limit`` and ``available`` are None."""
    quota = configured_quota(db, project_id)
    held = held_resources(db, [project_id])[project_id]
    agg = _aggregate_reservations(db, project_id)
    used_jobs, reserved = int(agg["used"]["jobs"]), agg["reserved"]
    used_hours = float(quota.used_gpu_hours) if quota is not None else 0.0
    summary: dict[str, Any] = {
        "project_id": project_id,
        "used": {
            "gpus": held.gpus,
            "cpu_cores": held.cpu_cores,
            "ram_mb": held.ram_mb,
            "concurrent_jobs": used_jobs,
            "gpu_hours": round(used_hours, 4),
        },
        "reserved": {
            "gpus": reserved["gpus"],
            "cpu_cores": reserved["cpu_cores"],
            "ram_mb": reserved["ram_mb"],
            "concurrent_jobs": reserved["jobs"],
        },
    }
    if quota is None:
        return {
            **summary,
            "limit": dict(_UNLIMITED),
            "guaranteed_min_gpus": 0,
            "limit_reduction_policy": LimitReductionPolicy.ALLOW_EXISTING_BLOCK_NEW.value,
            "available": dict(_UNLIMITED),
        }
    return {
        **summary,
        "limit": {
            "gpus": quota.max_gpus,
            "cpu_cores": quota.max_cpu_cores,
            "ram_mb": quota.max_ram_mb,
            "concurrent_jobs": quota.max_concurrent_jobs,
            "gpu_hours": quota.max_gpu_hours,
        },
        "guaranteed_min_gpus": quota.guaranteed_min_gpus,
        "limit_reduction_policy": quota.limit_reduction_policy.value,
        "available": {
            "gpus": _left(quota.max_gpus, held.gpus, 0),
            "cpu_cores": _left(quota.max_cpu_cores, held.cpu_cores, 0.0),
            "ram_mb": _left(quota.max_ram_mb, held.ram_mb, 0),
            "concurrent_jobs": _left(quota.max_concurrent_jobs, used_jobs + int(reserved["jobs"]), 0),
            "gpu_hours": None if quota.max_gpu_hours is None else max(0.0, round(float(quota.max_gpu_hours - used_hours), 4)),
        },
    }


def _left(limit: float | None, used: float, zero: float) -> float | None:
    """What is left of ``limit`` after ``used``, never below ``zero``; None when there is no limit."""
    return None if limit is None else max(zero, limit - used)
