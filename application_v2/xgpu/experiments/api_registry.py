"""Immutable Model Version Registry, Evaluation Gates, Promotion & Deployment REST API (Stage T1: D02)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from xgpu.audit.service import record_audit
from xgpu.auth.deps import principal_user, require_principal
from xgpu.auth.principal import Principal
from xgpu.authz.guards import load_editable
from xgpu.authz.policy import ENDPOINTS
from xgpu.clock import utcnow
from xgpu.db import get_db
from xgpu.endpoints import service as endpoint_service
from xgpu.experiments.gates import evaluate_promotion_gate, normalize_eval_gate_rules
from xgpu.experiments.models import ExperimentRun, ModelFamily, ModelStage, ModelVersion
from xgpu.storage.base import Storage
from xgpu.storage.deps import get_storage
from xgpu.tenancy.service import readable_project_ids, require_project_access
from xgpu.workloads.base import WorkloadError

router = APIRouter()


class ModelFamilyCreateIn(BaseModel):
    project_id: int
    name: str = Field(min_length=1, max_length=128)
    framework: str = Field(default="pytorch", max_length=64)
    license: str | None = Field(default=None, max_length=128)
    model_card: str | None = None
    require_eval_gate: bool = False
    eval_gate_rules: dict[str, Any] | None = None


class ModelFamilyUpdateIn(BaseModel):
    license: str | None = Field(default=None, max_length=128)
    model_card: str | None = None
    require_eval_gate: bool | None = None
    eval_gate_rules: dict[str, Any] | None = None


class ModelVersionCreateIn(BaseModel):
    artifact_uri: str = Field(min_length=1, max_length=512)
    artifact_digest: str = Field(min_length=10, max_length=128)
    io_signature: dict[str, Any] = Field(default_factory=dict)
    source_run_id: str | None = None
    base_version_id: str | None = None
    aliases: list[str] = Field(default_factory=list)


class ModelPromoteIn(BaseModel):
    stage: ModelStage
    alias: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=500)
    override_gate: bool = False


class ModelDeployIn(BaseModel):
    endpoint_name: str | None = Field(default=None, max_length=200)
    target_endpoint_id: str | None = None
    ai_model_id: int | None = None
    task: str = Field(default="text-generation", max_length=64)
    runtime: str = Field(default="simple-transformers", max_length=64)
    device: str = Field(default="CUDA", max_length=16)
    quantization: str = Field(default="auto", max_length=16)
    min_replicas: int = Field(default=1, ge=0, le=10)
    max_replicas: int = Field(default=1, ge=1, le=10)
    parallel_slots: int = Field(default=4, ge=1, le=32)
    context_length: int = Field(default=4096, ge=512, le=131072)
    kv_cache_quant: str = Field(default="q8_0", max_length=16)


def _authorized_project_ids(db: Session, principal: Principal, project_id: int | None) -> set[int]:
    if project_id is not None:
        require_project_access(db, principal, project_id, write=False)
        return {project_id}
    if principal.project_id is not None:
        require_project_access(db, principal, principal.project_id, write=False)
        return {principal.project_id}
    if principal.user is not None:
        return readable_project_ids(db, principal.user)
    return set()


def _present_version(fam: ModelFamily, mv: ModelVersion, runs_by_id: dict[str, ExperimentRun]) -> dict[str, Any]:
    run = runs_by_id.get(mv.source_run_id) if mv.source_run_id else None
    eval_gate = evaluate_promotion_gate(
        require_eval_gate=bool(fam.require_eval_gate),
        rules=fam.eval_gate_rules,
        source_run_status=run.status if run is not None else None,
        summary_metrics=run.summary_metrics if run is not None else None,
    )
    return {
        "id": mv.id,
        "family_id": mv.family_id,
        "version": mv.version,
        "artifact_uri": mv.artifact_uri,
        "artifact_digest": mv.artifact_digest,
        "io_signature": mv.io_signature or {},
        "source_run_id": mv.source_run_id,
        "source_run": (
            {
                "id": run.id,
                "name": run.name,
                "experiment_id": run.experiment_id,
                "status": run.status,
                "params": run.params or {},
                "summary_metrics": run.summary_metrics or {},
            }
            if run is not None
            else None
        ),
        "eval_gate": eval_gate,
        "base_version_id": mv.base_version_id,
        "stage": mv.stage.value,
        "aliases": mv.aliases or [],
        "promotion_history": list(mv.promotion_history or []),
        "created_at": mv.created_at.isoformat(),
    }


def _present_family(fam: ModelFamily, runs_by_id: dict[str, ExperimentRun]) -> dict[str, Any]:
    ordered_versions = sorted(fam.versions or [], key=lambda v: v.version, reverse=True)
    return {
        "id": fam.id,
        "project_id": fam.project_id,
        "name": fam.name,
        "framework": fam.framework,
        "license": fam.license,
        "model_card": fam.model_card,
        "require_eval_gate": bool(fam.require_eval_gate),
        "eval_gate_rules": dict(fam.eval_gate_rules or {}),
        "created_at": fam.created_at.isoformat(),
        "version_count": len(ordered_versions),
        "versions": [_present_version(fam, mv, runs_by_id) for mv in ordered_versions],
    }


@router.get("/models/v1/families")
def list_model_families(
    project_id: int | None = None,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """List ModelFamilies across accessible projects including immutable versions, promotion history & run metrics."""
    allowed = _authorized_project_ids(db, principal, project_id)
    if not allowed:
        return {"families": []}
    fams = (
        db.query(ModelFamily)
        .filter(ModelFamily.project_id.in_(sorted(allowed)))
        .order_by(ModelFamily.created_at.desc())
        .all()
    )
    run_ids = sorted({mv.source_run_id for f in fams for mv in (f.versions or []) if mv.source_run_id})
    runs_by_id = (
        {r.id: r for r in db.query(ExperimentRun).filter(ExperimentRun.id.in_(run_ids)).all()} if run_ids else {}
    )
    return {"families": [_present_family(f, runs_by_id) for f in fams]}


@router.delete("/models/v1/families/{family_id}", status_code=204)
def delete_model_family(
    family_id: str,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    fam = db.get(ModelFamily, family_id)
    if fam is None:
        raise HTTPException(status_code=404, detail="ModelFamily not found")
    require_project_access(db, principal, fam.project_id, write=True)
    db.delete(fam)
    db.commit()


def _parse_gate_rules_or_422(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        return normalize_eval_gate_rules(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/models/v1/families", status_code=201)
def create_model_family(
    data: ModelFamilyCreateIn,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    require_project_access(db, principal, data.project_id, write=True)
    rules = _parse_gate_rules_or_422(data.eval_gate_rules)
    fam = ModelFamily(
        project_id=data.project_id,
        user_id=principal.user_id,
        name=data.name,
        framework=data.framework,
        license=data.license,
        model_card=data.model_card,
        require_eval_gate=bool(data.require_eval_gate),
        eval_gate_rules=rules or {},
    )
    db.add(fam)
    db.commit()
    db.refresh(fam)
    return {
        "id": fam.id,
        "project_id": fam.project_id,
        "name": fam.name,
        "framework": fam.framework,
        "license": fam.license,
        "model_card": fam.model_card,
        "require_eval_gate": bool(fam.require_eval_gate),
        "eval_gate_rules": dict(fam.eval_gate_rules or {}),
    }


@router.patch("/models/v1/families/{family_id}")
def update_model_family(
    family_id: str,
    data: ModelFamilyUpdateIn,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Update a ModelFamily's governance policy (hard evaluation gate rules), license, or Markdown model card."""
    fam = db.get(ModelFamily, family_id)
    if fam is None:
        raise HTTPException(status_code=404, detail="ModelFamily not found")
    require_project_access(db, principal, fam.project_id, write=True)
    if data.license is not None:
        fam.license = data.license.strip() or None
    if data.model_card is not None:
        fam.model_card = data.model_card
    if data.require_eval_gate is not None:
        fam.require_eval_gate = bool(data.require_eval_gate)
    if data.eval_gate_rules is not None:
        fam.eval_gate_rules = _parse_gate_rules_or_422(data.eval_gate_rules) or {}
    record_audit(
        db,
        actor=(principal.kind.value, str(principal.actor_id)),
        action="model_family.updated",
        resource_type="model_family",
        resource_id=fam.id,
        project_id=fam.project_id,
        after={
            "require_eval_gate": bool(fam.require_eval_gate),
            "eval_gate_rules": dict(fam.eval_gate_rules or {}),
        },
    )
    db.commit()
    db.refresh(fam)
    run_ids = sorted({mv.source_run_id for mv in (fam.versions or []) if mv.source_run_id})
    runs_by_id = (
        {r.id: r for r in db.query(ExperimentRun).filter(ExperimentRun.id.in_(run_ids)).all()} if run_ids else {}
    )
    return _present_family(fam, runs_by_id)


@router.post("/models/v1/families/{family_id}/versions", status_code=201)
def register_model_version(
    family_id: str,
    data: ModelVersionCreateIn,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Register a new immutable ModelVersion (never overwrites prior weights, D02)."""
    fam = db.get(ModelFamily, family_id)
    if fam is None:
        raise HTTPException(status_code=404, detail="ModelFamily not found")
    require_project_access(db, principal, fam.project_id, write=True)

    prev = db.query(func.max(ModelVersion.version)).filter(ModelVersion.family_id == fam.id).scalar() or 0
    mv = ModelVersion(
        family_id=fam.id,
        version=prev + 1,
        artifact_uri=data.artifact_uri,
        artifact_digest=data.artifact_digest,
        io_signature=dict(data.io_signature),
        source_run_id=data.source_run_id,
        base_version_id=data.base_version_id,
        stage=ModelStage.STAGING,
        aliases=list(dict.fromkeys(data.aliases)),
        promotion_history=[],
    )
    db.add(mv)
    db.flush()
    record_audit(
        db,
        actor=(principal.kind.value, str(principal.actor_id)),
        action="model_version.created",
        resource_type="model_version",
        resource_id=mv.id,
        project_id=fam.project_id,
        after={"family_id": fam.id, "version": mv.version, "artifact_digest": mv.artifact_digest},
    )
    db.commit()
    db.refresh(mv)
    return {
        "id": mv.id,
        "family_id": mv.family_id,
        "version": mv.version,
        "artifact_uri": mv.artifact_uri,
        "artifact_digest": mv.artifact_digest,
        "source_run_id": mv.source_run_id,
        "base_version_id": mv.base_version_id,
        "stage": mv.stage.value,
        "aliases": mv.aliases,
    }


def _enforce_promotion_gate(db: Session, fam: ModelFamily, mv: ModelVersion, data: ModelPromoteIn) -> tuple[dict[str, Any], bool]:
    src_run = db.get(ExperimentRun, mv.source_run_id) if mv.source_run_id else None
    gate = evaluate_promotion_gate(
        require_eval_gate=bool(fam.require_eval_gate),
        rules=fam.eval_gate_rules,
        source_run_status=src_run.status if src_run is not None else None,
        summary_metrics=src_run.summary_metrics if src_run is not None else None,
    )
    if data.stage != ModelStage.PRODUCTION or not fam.require_eval_gate or gate["passed"]:
        return gate, False
    if not data.override_gate:
        raise HTTPException(
            status_code=412,
            detail=f"Evaluation gate blocked PRODUCTION promotion: {'; '.join(gate['violations'])}",
        )
    if len((data.note or "").strip()) < 8:
        raise HTTPException(
            status_code=422,
            detail="Overriding a failed evaluation gate requires an audit note of at least 8 characters",
        )
    return gate, True


@router.post("/models/v1/versions/{version_id}/promote")
def promote_model_version(
    version_id: str,
    data: ModelPromoteIn,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    mv = db.get(ModelVersion, version_id)
    if mv is None:
        raise HTTPException(status_code=404, detail="ModelVersion not found")
    fam = db.get(ModelFamily, mv.family_id)
    assert fam is not None
    require_project_access(db, principal, fam.project_id, write=True)

    gate, overridden = _enforce_promotion_gate(db, fam, mv, data)
    now = utcnow()
    prev_stage = mv.stage.value
    mv.stage = data.stage
    aliases = list(mv.aliases or [])
    if data.alias and data.alias not in aliases:
        aliases.append(data.alias)
    mv.aliases = aliases
    history = list(mv.promotion_history or [])
    history.append(
        {
            "from_stage": prev_stage,
            "to_stage": data.stage.value,
            "alias": data.alias,
            "note": data.note,
            "eval_gate_passed": gate["passed"],
            "gate_overridden": overridden,
            "gate_violations": gate["violations"] if overridden else [],
            "by": f"{principal.kind.value}:{principal.actor_id}",
            "at": now.isoformat(),
        }
    )
    mv.promotion_history = history
    record_audit(
        db,
        actor=(principal.kind.value, str(principal.actor_id)),
        action="model_version.promoted",
        resource_type="model_version",
        resource_id=mv.id,
        project_id=fam.project_id,
        after={
            "from_stage": prev_stage,
            "to_stage": data.stage.value,
            "alias": data.alias,
            "eval_gate_passed": gate["passed"],
            "gate_overridden": overridden,
        },
    )
    db.commit()
    return {
        "id": mv.id,
        "version": mv.version,
        "stage": mv.stage.value,
        "aliases": mv.aliases,
        "eval_gate": gate,
        "promotion_history": mv.promotion_history,
    }


def _resolve_deploy_ai_model_id(db: Session, mv: ModelVersion, explicit_id: int | None) -> int:
    if explicit_id is not None:
        return int(explicit_id)
    uri = str(mv.artifact_uri or "").strip()
    if uri.startswith("ai-model://"):
        tail = uri[len("ai-model://") :].split("/", 1)[0]
        if tail.isdigit():
            return int(tail)
    if mv.source_run_id:
        run = db.get(ExperimentRun, mv.source_run_id)
        raw_id = (run.params or {}).get("ai_model_id") if run is not None else None
        if raw_id is not None and str(raw_id).isdigit():
            return int(raw_id)
    raise HTTPException(
        status_code=422,
        detail="Provide ai_model_id or register artifact_uri as 'ai-model://<id>' to deploy this version",
    )


@router.post("/models/v1/versions/{version_id}/deploy", status_code=201)
def deploy_model_version(
    version_id: str,
    data: ModelDeployIn,
    principal: Principal = Depends(require_principal("endpoints:manage")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """Deploy a registered ModelVersion as a new InferenceEndpoint or a canary EndpointRevision."""
    mv = db.get(ModelVersion, version_id)
    if mv is None:
        raise HTTPException(status_code=404, detail="ModelVersion not found")
    fam = db.get(ModelFamily, mv.family_id)
    assert fam is not None
    require_project_access(db, principal, fam.project_id, write=True)

    ai_model_id = _resolve_deploy_ai_model_id(db, mv, data.ai_model_id)
    user = principal_user(principal)
    deploy_params: dict[str, Any] = {
        "ai_model_id": ai_model_id,
        "task": data.task,
        "runtime": data.runtime,
        "device": data.device,
        "quantization": data.quantization,
        "parallel_slots": data.parallel_slots,
        "context_length": data.context_length,
        "kv_cache_quant": data.kv_cache_quant,
    }
    try:
        if data.target_endpoint_id:
            endpoint = load_editable(db, principal, ENDPOINTS, data.target_endpoint_id)
            rev = endpoint_service.create_revision(db, storage, user, endpoint, deploy_params)
            mode = "canary_revision"
        else:
            ep_name = (data.endpoint_name or f"{fam.name}-v{mv.version}").strip()[:200]
            endpoint = endpoint_service.create_endpoint(
                db,
                storage,
                user,
                ep_name,
                deploy_params,
                project_id=fam.project_id,
                min_replicas=data.min_replicas,
                max_replicas=max(data.min_replicas, data.max_replicas),
            )
            rev = endpoint.revisions[0]
            mode = "new_endpoint"
    except WorkloadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    record_audit(
        db,
        actor=(principal.kind.value, str(principal.actor_id)),
        action="model_version.deployed",
        resource_type="model_version",
        resource_id=mv.id,
        project_id=fam.project_id,
        after={
            "endpoint_id": endpoint.id,
            "revision_id": rev.id,
            "mode": mode,
            "runtime": data.runtime,
            "ai_model_id": ai_model_id,
        },
    )
    db.commit()
    return {
        "endpoint_id": endpoint.id,
        "endpoint_name": endpoint.name,
        "revision_id": rev.id,
        "revision_number": rev.revision_number,
        "version_id": mv.id,
        "family_name": fam.name,
        "version": mv.version,
        "stage": mv.stage.value,
        "mode": mode,
    }


@router.get("/models/v1/versions/{version_id}/lineage")
def get_model_version_lineage(
    version_id: str,
    principal: Principal = Depends(require_principal()),
    db: Session = Depends(get_db),
):
    """Return full immutable lineage: dataset -> source_run -> base_version -> model_version (D02)."""
    mv = db.get(ModelVersion, version_id)
    if mv is None:
        raise HTTPException(status_code=404, detail="ModelVersion not found")
    fam = db.get(ModelFamily, mv.family_id)
    assert fam is not None
    require_project_access(db, principal, fam.project_id, write=False)

    run = db.get(ExperimentRun, mv.source_run_id) if mv.source_run_id else None
    base_mv = db.get(ModelVersion, mv.base_version_id) if mv.base_version_id else None
    return {
        "model_version": {
            "id": mv.id,
            "family_name": fam.name,
            "version": mv.version,
            "artifact_uri": mv.artifact_uri,
            "artifact_digest": mv.artifact_digest,
            "stage": mv.stage.value,
            "aliases": mv.aliases,
        },
        "source_run": (
            {
                "id": run.id,
                "experiment_id": run.experiment_id,
                "dataset_version_id": run.dataset_version_id,
                "params": run.params,
                "summary_metrics": run.summary_metrics,
            }
            if run is not None
            else None
        ),
        "base_model_version": (
            {"id": base_mv.id, "version": base_mv.version, "artifact_digest": base_mv.artifact_digest}
            if base_mv is not None
            else None
        ),
    }
