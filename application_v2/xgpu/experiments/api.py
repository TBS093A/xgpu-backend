"""REST API for Experiments, Runs, Structured Training Metrics, RunManifest Clone & Model Version Registry (Stage T1: M01-M04, D02)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from xgpu.auth.deps import require_principal
from xgpu.auth.principal import Principal
from xgpu.db import get_db
from xgpu.experiments.api_registry import router as registry_router
from xgpu.experiments.arena import ARENA_RUBRICS, run_eval_arena
from xgpu.experiments.metrics_sink import MetricPoint, PostgresMetricSink
from xgpu.experiments.models import Experiment, ExperimentRun, ModelFamily, ModelVersion, RunMetric
from xgpu.experiments.reproducibility import ArtifactUnavailableError, RunManifest, build_clone_spec
from xgpu.storage.base import Storage
from xgpu.storage.deps import get_storage
from xgpu.tenancy.service import readable_project_ids, require_project_access

router = APIRouter(tags=["experiments"])
_metric_sink = PostgresMetricSink()


class ExperimentCreateIn(BaseModel):
    project_id: int
    name: str = Field(min_length=1, max_length=128)
    description: str | None = None
    tags: list[str] = Field(default_factory=list)


class RunCreateIn(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    job_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    dataset_version_id: str | None = None
    base_model_version_id: str | None = None
    manifest: dict[str, Any] | None = None


class MetricPointIn(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    step: int = Field(ge=0)
    value: float
    rank: int = Field(default=0, ge=0)


class MetricBatchIn(BaseModel):
    points: list[MetricPointIn] = Field(min_length=1, max_length=20_000)


# --- Experiments & Runs (M01, M02, M04) ---------------------------------------------------------


def _authorized_experiment_project_ids(db: Session, principal: Principal, project_id: int | None) -> set[int]:
    if project_id is not None:
        require_project_access(db, principal, project_id, write=False)
        return {project_id}
    if principal.project_id is not None:
        require_project_access(db, principal, principal.project_id, write=False)
        return {principal.project_id}
    if principal.user is not None:
        return readable_project_ids(db, principal.user)
    return set()


@router.get("/experiments/v1/experiments")
def list_experiments(
    project_id: int | None = None,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """List Experiments across accessible projects with run counts and latest activity."""
    allowed = _authorized_experiment_project_ids(db, principal, project_id)
    if not allowed:
        return {"experiments": []}
    exps = (
        db.query(Experiment)
        .filter(Experiment.project_id.in_(sorted(allowed)))
        .order_by(Experiment.created_at.desc())
        .all()
    )
    exp_ids = [e.id for e in exps]
    stats_by_exp: dict[str, tuple[int, Any]] = {}
    if exp_ids:
        rows = (
            db.query(
                ExperimentRun.experiment_id,
                func.count(ExperimentRun.id),
                func.max(ExperimentRun.created_at),
            )
            .filter(ExperimentRun.experiment_id.in_(exp_ids))
            .group_by(ExperimentRun.experiment_id)
            .all()
        )
        stats_by_exp = {eid: (int(cnt), latest) for eid, cnt, latest in rows}
    return {
        "experiments": [
            {
                "id": e.id,
                "project_id": e.project_id,
                "name": e.name,
                "description": e.description,
                "tags": e.tags or [],
                "run_count": stats_by_exp.get(e.id, (0, None))[0],
                "latest_run_at": (
                    stats_by_exp[e.id][1].isoformat() if e.id in stats_by_exp and stats_by_exp[e.id][1] else None
                ),
                "created_at": e.created_at.isoformat(),
            }
            for e in exps
        ]
    }


@router.post("/experiments/v1/experiments", status_code=201)
def create_experiment(
    data: ExperimentCreateIn,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    require_project_access(db, principal, data.project_id, write=True)
    exp = Experiment(
        project_id=data.project_id,
        user_id=principal.user_id,
        name=data.name,
        description=data.description,
        tags=list(dict.fromkeys(data.tags)),
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return {
        "id": exp.id,
        "project_id": exp.project_id,
        "name": exp.name,
        "description": exp.description,
        "tags": exp.tags,
        "created_at": exp.created_at.isoformat(),
    }


@router.post("/experiments/v1/experiments/{experiment_id}/runs", status_code=201)
def create_run(
    experiment_id: str,
    data: RunCreateIn,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    exp = db.get(Experiment, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    require_project_access(db, principal, exp.project_id, write=True)

    manifest_dict = None
    if data.manifest is not None:
        try:
            manifest_dict = RunManifest.from_dict(data.manifest).to_dict()
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid RunManifest: {exc}") from exc

    run = ExperimentRun(
        experiment_id=exp.id,
        project_id=exp.project_id,
        user_id=principal.user_id,
        job_id=data.job_id,
        name=data.name,
        tags=list(dict.fromkeys(data.tags)),
        notes=data.notes,
        params=dict(data.params),
        dataset_version_id=data.dataset_version_id,
        base_model_version_id=data.base_model_version_id,
        manifest=manifest_dict,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return {
        "id": run.id,
        "experiment_id": run.experiment_id,
        "project_id": run.project_id,
        "job_id": run.job_id,
        "name": run.name,
        "status": run.status,
        "tags": run.tags,
        "params": run.params,
        "summary_metrics": run.summary_metrics,
        "dataset_version_id": run.dataset_version_id,
        "base_model_version_id": run.base_model_version_id,
        "manifest": run.manifest,
    }


@router.get("/experiments/v1/experiments/{experiment_id}/compare")
def compare_experiment_runs(
    experiment_id: str,
    tag: str | None = None,
    dataset_version_id: str | None = None,
    base_model_version_id: str | None = None,
    param_key: str | None = None,
    param_value: str | None = None,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Filter and compare logical Runs within an Experiment by tags, dataset, model & params (M01)."""
    exp = db.get(Experiment, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    require_project_access(db, principal, exp.project_id, write=False)

    q = db.query(ExperimentRun).filter(ExperimentRun.experiment_id == exp.id)
    if dataset_version_id is not None:
        q = q.filter(ExperimentRun.dataset_version_id == dataset_version_id)
    if base_model_version_id is not None:
        q = q.filter(ExperimentRun.base_model_version_id == base_model_version_id)
    runs = q.order_by(ExperimentRun.created_at.asc()).all()

    matched = []
    for r in runs:
        if tag is not None and tag not in (r.tags or []):
            continue
        if param_key is not None and str((r.params or {}).get(param_key)) != str(param_value):
            continue
        matched.append(
            {
                "id": r.id,
                "name": r.name,
                "status": r.status,
                "job_id": r.job_id,
                "tags": r.tags,
                "params": r.params,
                "summary_metrics": r.summary_metrics,
                "dataset_version_id": r.dataset_version_id,
                "base_model_version_id": r.base_model_version_id,
                "has_manifest": bool(r.manifest),
                "created_at": r.created_at.isoformat(),
            }
        )
    return {"experiment_id": exp.id, "runs": matched}


@router.get("/experiments/v1/experiments/{experiment_id}/series")
def compare_experiment_metric_series(
    experiment_id: str,
    metric: str | None = None,
    run_ids: str | None = None,
    max_points: int = 300,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Fetch metric curves for multiple Runs in an Experiment for side-by-side overlay plotting."""
    exp = db.get(Experiment, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    require_project_access(db, principal, exp.project_id, write=False)

    q = db.query(ExperimentRun).filter(ExperimentRun.experiment_id == exp.id)
    if run_ids:
        wanted = [item.strip() for item in run_ids.split(",") if item.strip()]
        if wanted:
            q = q.filter(ExperimentRun.id.in_(wanted))
    runs = q.order_by(ExperimentRun.created_at.asc()).all()
    all_run_ids = [r.id for r in runs]

    available_metrics: list[str] = []
    if all_run_ids:
        metric_rows = (
            db.query(RunMetric.name)
            .filter(RunMetric.run_id.in_(all_run_ids))
            .distinct()
            .order_by(RunMetric.name.asc())
            .all()
        )
        available_metrics = [row[0] for row in metric_rows]

    selected_metric = metric or (available_metrics[0] if available_metrics else None)
    series_runs = []
    if selected_metric:
        for r in runs:
            series = _metric_sink.query_series(
                db,
                run_id=r.id,
                name=selected_metric,
                max_points=max(10, min(int(max_points), 2000)),
            )
            if series["points"]:
                series_runs.append(
                    {
                        "run_id": r.id,
                        "run_name": r.name,
                        "status": r.status,
                        "params": r.params or {},
                        "summary_metrics": r.summary_metrics or {},
                        "total_points": series["total_points"],
                        "downsampled": series["downsampled"],
                        "points": series["points"],
                    }
                )
    return {
        "experiment_id": exp.id,
        "metric": selected_metric,
        "available_metrics": available_metrics,
        "runs": series_runs,
    }


@router.delete("/experiments/v1/experiments/{experiment_id}", status_code=204)
def delete_experiment(
    experiment_id: str,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    exp = db.get(Experiment, experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    require_project_access(db, principal, exp.project_id, write=True)
    db.delete(exp)
    db.commit()


@router.delete("/experiments/v1/runs/{run_id}", status_code=204)
def delete_run(
    run_id: str,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    require_project_access(db, principal, run.project_id, write=True)
    db.delete(run)
    db.commit()


@router.post("/experiments/v1/runs/{run_id}/metrics", status_code=201)
def ingest_run_metrics(
    run_id: str,
    data: MetricBatchIn,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Idempotent batched training metric ingestion keyed by (run_id, name, step, rank) (M02)."""
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    require_project_access(db, principal, run.project_id, write=True)

    inserted = _metric_sink.ingest_batch(
        db,
        run_id=run.id,
        points=[MetricPoint(name=p.name, step=p.step, value=p.value, rank=p.rank) for p in data.points],
    )
    db.commit()
    return {"run_id": run.id, "received": len(data.points), "inserted": inserted}


@router.get("/experiments/v1/runs/{run_id}/metrics/{metric_name}")
def query_run_metric_series(
    run_id: str,
    metric_name: str,
    rank: int | None = None,
    max_points: int | None = 500,
    export_full: bool = False,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Read downsampled curve or export full training metric series per rank (M02)."""
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    require_project_access(db, principal, run.project_id, write=False)
    return _metric_sink.query_series(
        db,
        run_id=run.id,
        name=metric_name,
        rank=rank,
        max_points=None if export_full else max_points,
    )


@router.get("/experiments/v1/runs/{run_id}/manifest")
def export_run_manifest(
    run_id: str,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Export the immutable RunManifest for reproducible re-execution / CLI export-manifest (M04 + X01)."""
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    require_project_access(db, principal, run.project_id, write=False)
    if not run.manifest:
        raise HTTPException(status_code=404, detail="Run does not have a recorded RunManifest")
    return {
        "run_id": run.id,
        "experiment_id": run.experiment_id,
        "project_id": run.project_id,
        "manifest": run.manifest,
    }


@router.post("/experiments/v1/runs/{run_id}/clone")
def clone_run_reproducible(
    run_id: str,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Clone-and-rerun using exact pinned digests from RunManifest; errors if a pinned artifact was deleted (M04)."""
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    require_project_access(db, principal, run.project_id, write=True)
    if not run.manifest:
        raise HTTPException(status_code=422, detail="Run does not have an immutable RunManifest")

    manifest = RunManifest.from_dict(run.manifest)
    available_models = {
        row[0]
        for row in db.query(ModelVersion.id)
        .join(ModelFamily, ModelFamily.id == ModelVersion.family_id)
        .filter(ModelFamily.project_id == run.project_id)
        .all()
    }
    from xgpu.catalog.models import DatasetVersion

    available_datasets = {str(row[0]) for row in db.query(DatasetVersion.id).all()}
    try:
        clone_spec = build_clone_spec(
            manifest,
            available_model_versions=available_models,
            available_dataset_versions=available_datasets,
        )
    except ArtifactUnavailableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    cloned = ExperimentRun(
        experiment_id=run.experiment_id,
        project_id=run.project_id,
        user_id=principal.user_id,
        name=f"{run.name}-clone",
        tags=list(run.tags or []),
        params=dict(manifest.params),
        dataset_version_id=run.dataset_version_id,
        base_model_version_id=run.base_model_version_id,
        manifest=manifest.to_dict(),
    )
    db.add(cloned)
    db.commit()
    db.refresh(cloned)
    return {"cloned_from_run_id": run.id, "run_id": cloned.id, "clone_spec": clone_spec}


# Model Version Registry routes live in xgpu.experiments.api_registry.
router.include_router(registry_router)


# --- Model Evaluation Arena (LLM-as-a-Judge & Deterministic Rubrics) ----------------------------


class EvalArenaRunIn(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    candidate_endpoint_ids: list[str] = Field(min_length=2, max_length=6)
    prompts: list[Any] | None = None
    dataset_id: int | None = None
    judge_endpoint_id: str | None = None
    rubric: str = Field(default="general", max_length=32)
    custom_rubric: str | None = Field(default=None, max_length=2000)
    project_id: int | None = None
    max_tokens: int = Field(default=256, ge=16, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=120.0, ge=5.0, le=300.0)
    save_to_experiment: bool = True


@router.get("/experiments/v1/arena/rubrics")
def list_arena_rubrics(_principal: Principal = Depends(require_principal())):
    """List built-in evaluation rubrics for the Eval Arena (LLM-as-a-Judge)."""
    return {"rubrics": ARENA_RUBRICS}


@router.post("/experiments/v1/arena/run")
def execute_eval_arena(
    data: EvalArenaRunIn,
    principal: Principal = Depends(require_principal("inference:invoke")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """Run a side-by-side Eval Arena comparing 2..6 endpoints and auto-logging into Experiments."""
    return run_eval_arena(
        db,
        principal,
        storage,
        name=data.name,
        candidate_endpoint_ids=data.candidate_endpoint_ids,
        prompts=data.prompts,
        dataset_id=data.dataset_id,
        judge_endpoint_id=data.judge_endpoint_id,
        rubric=data.rubric,
        custom_rubric=data.custom_rubric,
        project_id=data.project_id,
        max_tokens=data.max_tokens,
        temperature=data.temperature,
        timeout_seconds=data.timeout_seconds,
        save_to_experiment=data.save_to_experiment,
    )
