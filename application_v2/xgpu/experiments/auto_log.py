"""Automatic training metric ingestion from worker logs into ExperimentRun + MetricSink."""

from __future__ import annotations

import json
import math
from typing import Any

from sqlalchemy.orm import Session

from xgpu.clock import utcnow
from xgpu.experiments.metrics_sink import MetricPoint, PostgresMetricSink
from xgpu.experiments.models import Experiment, ExperimentRun

_PREFIXES = ("XGPU_METRIC:", "Metrics:")
_SKIP_KEYS = frozenset({"step", "global_step", "rank", "epoch_str"})
_sink = PostgresMetricSink()


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    stripped = raw.strip()
    for prefix in _PREFIXES:
        if stripped.startswith(prefix):
            payload = stripped[len(prefix) :].strip()
            if not payload.startswith("{"):
                return None
            try:
                parsed = json.loads(payload)
            except (ValueError, TypeError):
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _safe_nonneg_int(raw: Any, fallback: int) -> int:
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return fallback


def _parse_single_metric_line(raw: str, *, default_rank: int, fallback_step: int) -> list[MetricPoint]:
    data = _extract_json_dict(raw)
    if data is None:
        return []
    step = _safe_nonneg_int(data.get("step", data.get("global_step", fallback_step)), fallback_step)
    rank = _safe_nonneg_int(data.get("rank", default_rank), default_rank)
    points: list[MetricPoint] = []
    for key, val in data.items():
        if key in _SKIP_KEYS or isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        fval = float(val)
        name = str(key).strip()[:128]
        if name and math.isfinite(fval):
            points.append(MetricPoint(name=name, step=step, value=fval, rank=rank))
    return points


def parse_metric_lines(lines: list[str], *, default_rank: int = 0) -> list[MetricPoint]:
    """Extract structured MetricPoints from worker log lines prefixed with ``XGPU_METRIC:`` or ``Metrics:``."""
    points: list[MetricPoint] = []
    for idx, line in enumerate(lines):
        if "Metrics:" not in line and "XGPU_METRIC:" not in line:
            continue
        points.extend(_parse_single_metric_line(line, default_rank=default_rank, fallback_step=idx))
    return points


def ensure_experiment(
    db: Session,
    *,
    project_id: int,
    user_id: int | None,
    name: str,
    description: str = "",
    tags: list[str] | None = None,
) -> Experiment:
    """Find an experiment by ``(project_id, name)`` or create it."""
    existing = (
        db.query(Experiment)
        .filter(Experiment.project_id == project_id, Experiment.name == name)
        .order_by(Experiment.created_at.asc())
        .first()
    )
    if existing is not None:
        return existing
    exp = Experiment(
        project_id=project_id,
        user_id=user_id,
        name=name[:128],
        description=description or None,
        tags=list(dict.fromkeys(tags or [])),
    )
    db.add(exp)
    db.flush()
    return exp


def _resolve_or_create_job_run(db: Session, *, job: Any) -> ExperimentRun | None:
    existing = db.query(ExperimentRun).filter(ExperimentRun.job_id == job.id).first()
    if existing is not None:
        return existing
    if getattr(job, "project_id", None) is None:
        return None
    workload = str(getattr(job, "workload_type", "training") or "training")
    exp = ensure_experiment(
        db,
        project_id=int(job.project_id),
        user_id=getattr(job, "user_id", None),
        name=f"auto-{workload}",
        description=f"Automatically captured training runs for {workload} jobs.",
        tags=["auto", workload],
    )
    run = ExperimentRun(
        experiment_id=exp.id,
        project_id=int(job.project_id),
        user_id=getattr(job, "user_id", None),
        job_id=job.id,
        name=f"{workload}-{str(job.id)[:8]}",
        status="RUNNING",
        tags=["auto", workload],
        params=dict(getattr(job, "params", None) or {}),
    )
    db.add(run)
    db.flush()
    return run


def ingest_job_log_metrics(db: Session, *, job: Any, rank: int, lines: list[str]) -> int:
    """Parse structured metric lines from a job attempt and persist them to the linked ExperimentRun."""
    if not lines:
        return 0
    points = parse_metric_lines(lines, default_rank=rank)
    if not points:
        return 0
    run = _resolve_or_create_job_run(db, job=job)
    if run is None:
        return 0
    return _sink.ingest_batch(db, run_id=run.id, points=points)


def sync_job_run_status(db: Session, *, job: Any) -> None:
    """Mirror terminal job status (SUCCEEDED / FAILED / CANCELLED) onto any linked ExperimentRuns."""
    runs = db.query(ExperimentRun).filter(ExperimentRun.job_id == job.id).all()
    if not runs:
        return
    status_val = job.status.value if hasattr(job.status, "value") else str(job.status)
    now = utcnow()
    for run in runs:
        run.status = status_val
        run.updated_at = now
    db.flush()
