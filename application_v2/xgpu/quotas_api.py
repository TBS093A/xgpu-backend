"""REST API for project resource quotas: ``GET/PUT /projects/{project_id}/quotas``.

The quota rules (reservation, limit reduction, summaries) live in ``xgpu.quotas_policy``; this
module only maps them to HTTP.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from xgpu.auth.deps import get_current_principal
from xgpu.auth.principal import Principal
from xgpu.db import get_db
from xgpu.quotas_policy import LimitReductionPolicy, quota_summary, update_project_quota
from xgpu.tenancy.models import Project
from xgpu.tenancy.service import can_manage_project, require_project_access

router = APIRouter(tags=["quotas"])


_LIMIT_FIELDS = ("max_gpus", "max_cpu_cores", "max_ram_mb", "max_concurrent_jobs", "max_gpu_hours")


class ProjectQuotaUpdateSchema(BaseModel):
    """A limit left out keeps its value; a limit sent as null is lifted (no limit)."""

    max_gpus: int | None = Field(default=None, ge=0, le=10000)
    max_cpu_cores: float | None = Field(default=None, ge=0.0, le=1_000_000.0)
    max_ram_mb: int | None = Field(default=None, ge=0)
    max_concurrent_jobs: int | None = Field(default=None, ge=0, le=100000)
    max_gpu_hours: float | None = Field(default=None, ge=0.0)
    guaranteed_min_gpus: int | None = Field(default=None, ge=0, le=10000)
    limit_reduction_policy: LimitReductionPolicy | None = None


@router.get("/projects/{project_id}/quotas")
def get_project_quotas(
    project_id: int,
    principal: Principal = Depends(get_current_principal),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    require_project_access(db, principal, project_id, write=False)
    return quota_summary(db, project_id)


@router.put("/projects/{project_id}/quotas")
def put_project_quotas(
    project_id: int,
    body: ProjectQuotaUpdateSchema,
    principal: Principal = Depends(get_current_principal),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if db.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if not can_manage_project(db, principal, project_id):
        raise HTTPException(status_code=403, detail="Project admin permission required")
    try:
        limits = {name: getattr(body, name) for name in _LIMIT_FIELDS if name in body.model_fields_set}
        _quota, preempt_jobs = update_project_quota(
            db,
            project_id=project_id,
            **limits,
            guaranteed_min_gpus=body.guaranteed_min_gpus,
            limit_reduction_policy=body.limit_reduction_policy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    db.commit()
    summary = quota_summary(db, project_id)
    summary["preempt_excess_job_ids"] = preempt_jobs
    return summary
