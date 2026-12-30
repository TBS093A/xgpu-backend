"""3D models, AI models, renders and datasets.

Access rules come from ``xgpu.authz`` (one policy for every shared / project-scoped resource);
files are moved by clients and agents through presigned URLs from the ``Storage`` port, never
through the backend.
"""

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from sqlalchemy.orm import Session

from xgpu.auth.deps import require_principal
from xgpu.auth.principal import Principal
from xgpu.authz.guards import load_editable, load_readable, load_removable
from xgpu.authz.policy import AI_MODELS, RENDERS, THREE_D_MODELS, SharedResource, can_edit, visible
from xgpu.catalog.api_datasets import router as datasets_router
from xgpu.catalog.huggingface import (
    HttpHuggingFaceClient,
    HuggingFaceClient,
    get_huggingface_pull,
    list_model_pulls,
    search_huggingface_models,
    start_huggingface_pull,
)
from xgpu.catalog.models import AiModel, ThreeDModel
from xgpu.catalog.schemas import (
    AiModelCreateSchema,
    AiModelPullResponseSchema,
    AiModelResponseSchema,
    AiModelTaxonomyResponseSchema,
    AiModelUpdateSchema,
    HuggingFaceModelSummarySchema,
    HuggingFacePullCreateSchema,
    HuggingFacePullResponseSchema,
    HuggingFaceSearchResponseSchema,
    ModelPreviewJobSchema,
    StorageCleanupPreviewSchema,
    StorageCleanupRequestSchema,
    StorageCleanupResultSchema,
    StorageStatsResponseSchema,
    StoredFile,
    TaxonomyOptionSchema,
    ThreeDModelCreateSchema,
    ThreeDModelResponseSchema,
    ThreeDModelUpdateSchema,
    ThreeDModelVersionCreateSchema,
    ThreeDRenderResponseSchema,
    ThreeDRenderUpdateSchema,
    UploadPolicy,
)
from xgpu.catalog.storage_stats import (
    VALID_CLEANUP_CATEGORIES,
    cleanup_stale_artifacts,
    compute_storage_stats,
    enforce_storage_quota,
    find_stale_artifacts,
    get_object_sizes,
    invalidate_storage_cache,
    model_3d_size_bytes,
    prefix_size_bytes,
)
from xgpu.catalog.taxonomy import (
    ARCHITECTURES_CATALOG,
    TASKS_CATALOG,
    normalize_architecture,
    normalize_task,
    resolve_model_taxonomy,
)
from xgpu.db import get_db
from xgpu.web.pagination import Page, PageParams, paginate
from xgpu.storage.base import Storage
from xgpu.storage.deps import get_storage
from xgpu.tenancy.service import require_project_access

router = APIRouter(tags=["catalog"])


def next_version(version: str) -> str:
    """``"1.9"`` -> ``"1.10"``: versions are major.minor counters, not floats."""
    major, _, minor = (version or "1.0").partition(".")
    return f"{major}.{int(minor or 0) + 1}"


def _files(storage: Storage, prefix: str) -> list[StoredFile]:
    return [StoredFile(key=key, url=storage.presign_get(key)) for key in storage.list(prefix)]


def _list(
    db: Session,
    principal: Principal,
    resource: SharedResource,
    params: PageParams,
    schema,
    project_id: int | None = None,
) -> dict:
    if project_id is not None:
        require_project_access(db, principal, project_id, write=False)
    return paginate(
        visible(db, principal, resource, project_id=project_id),
        params,
        resource.model.id,
        getattr(schema, "model_validate", schema),
    )


def _owner_user_id(principal: Principal) -> int:
    if principal.user_id is None:
        raise HTTPException(status_code=403, detail="Service account has no backing user owner")
    return principal.user_id


def _save(db: Session, obj):
    """Insert ``obj``, derive its storage path from the new id, commit."""
    db.add(obj)
    db.flush()
    obj.assign_path()
    db.commit()
    db.refresh(obj)
    return obj


def _remove(db: Session, storage: Storage, obj) -> None:
    """Delete the row first: if storage then fails, only orphaned files remain, never a row
    pointing at missing files."""
    prefix = obj.storage_prefix
    db.delete(obj)
    db.commit()
    storage.delete_prefix(prefix)
    invalidate_storage_cache(storage)


# --- storage usage & capacity -------------------------------------------------------------------


@router.get("/storage/stats", response_model=StorageStatsResponseSchema)
def get_storage_stats(
    project_id: int | None = None,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """Per-section storage usage, quotas, >85% disk-pressure alerts, and reclaimable stale artifact summary."""
    if project_id is not None:
        require_project_access(db, principal, project_id, write=False)
    return compute_storage_stats(db, principal, storage, project_id=project_id)


@router.get("/storage/cleanup/preview", response_model=StorageCleanupPreviewSchema)
def preview_storage_cleanup(
    min_age_hours: float = Query(default=24.0, ge=0.0, le=8760.0),
    include_failed_jobs: bool = Query(default=True),
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """Dry-run scan of stale/unreferenced storage objects eligible for cleanup (tenant-scoped)."""
    plan = find_stale_artifacts(
        db,
        principal,
        storage,
        min_age_hours=min_age_hours,
        include_failed_jobs=include_failed_jobs,
    )
    plan.pop("_keys", None)
    return StorageCleanupPreviewSchema(**plan)


@router.post("/storage/cleanup", response_model=StorageCleanupResultSchema)
def run_storage_cleanup(
    data: StorageCleanupRequestSchema,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """Delete stale/unreferenced artifacts from object storage (or dry-run simulate)."""
    cats: set[str] | None = None
    if data.categories is not None:
        unknown = [c for c in data.categories if c not in VALID_CLEANUP_CATEGORIES]
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown cleanup categories: {unknown}. Allowed: {sorted(VALID_CLEANUP_CATEGORIES)}",
            )
        cats = set(data.categories)
    result = cleanup_stale_artifacts(
        db,
        principal,
        storage,
        min_age_hours=data.min_age_hours,
        include_failed_jobs=data.include_failed_jobs,
        categories=cats,
        dry_run=data.dry_run,
    )
    return StorageCleanupResultSchema(**result)


# --- 3D models ----------------------------------------------------------------------------------

_BROWSER_3D_EXTENSIONS = frozenset({"glb", "gltf", "obj", "stl", "ply", "splat"})


def _three_d_model(model: ThreeDModel, storage: Storage, *, upload: bool = False) -> ThreeDModelResponseSchema:
    all_sizes = get_object_sizes(storage)
    data = ThreeDModelResponseSchema.model_validate(model)
    data.size_bytes = model_3d_size_bytes(all_sizes, model)
    data.download_url = storage.presign_get(model.path)
    ext = (model.extension or "").lower().lstrip(".")
    if ext in _BROWSER_3D_EXTENSIONS:
        data.preview_url = data.download_url
        data.preview_extension = ext
    else:
        preview_key = f"{model.storage_prefix}preview.glb"
        if preview_key in all_sizes:
            data.preview_url = storage.presign_get(preview_key)
            data.preview_extension = "glb"
    if upload:
        data.upload_url = storage.presign_put(model.path)
    return data


@router.get("/3d/models", response_model=Page[ThreeDModelResponseSchema])
def get_models(
    params: PageParams = Depends(),
    project_id: int | None = None,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    all_sizes = get_object_sizes(storage)

    def _serialize(model: ThreeDModel) -> ThreeDModelResponseSchema:
        row = ThreeDModelResponseSchema.model_validate(model)
        row.size_bytes = model_3d_size_bytes(all_sizes, model)
        return row

    return _list(db, principal, THREE_D_MODELS, params, _serialize, project_id=project_id)


@router.get("/3d/models/{model_id}", response_model=ThreeDModelResponseSchema)
def get_model(
    model_id: int,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    return _three_d_model(load_readable(db, principal, THREE_D_MODELS, model_id), storage)


@router.post("/3d/models/{model_id}/preview", response_model=ModelPreviewJobSchema, status_code=202)
def generate_model_preview(
    model_id: int,
    principal: Principal = Depends(require_principal("jobs:submit")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """Export a .blend 3D model to an interactive browser-viewable preview.glb via a fast Blender worker job."""
    from xgpu.identity.models import User
    from xgpu.jobs.service import submit_job
    from xgpu.workloads.base import WorkloadError

    model = load_readable(db, principal, THREE_D_MODELS, model_id)
    ext = (model.extension or "").lower().lstrip(".")
    if ext != "blend":
        raise HTTPException(
            status_code=422,
            detail=f"3D preview export is only required for .blend files (got .{ext})",
        )
    user = db.get(User, _owner_user_id(principal))
    if user is None:
        raise HTTPException(status_code=403, detail="User not found")
    try:
        job = submit_job(
            db,
            storage,
            user,
            "blender-render",
            {"model_id": model.id, "preview_glb": True, "device": "CPU"},
            project_id=model.project_id if model.project_id is not None else principal.project_id,
        )
    except WorkloadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    db.commit()
    return ModelPreviewJobSchema(job_id=job.id, status=job.status.value, model_id=model.id)


@router.post("/3d/models", response_model=ThreeDModelResponseSchema)
def create_model(
    data: ThreeDModelCreateSchema,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    target_project_id = data.project_id if data.project_id is not None else principal.project_id
    require_project_access(db, principal, target_project_id, write=True)
    declared_bytes = int(data.size) if str(data.size or "").strip().isdigit() else 0
    enforce_storage_quota(db, principal, storage, project_id=target_project_id, additional_bytes=declared_bytes)
    payload = data.model_dump(exclude={"project_id"})
    model = _save(
        db,
        ThreeDModel(user_id=_owner_user_id(principal), project_id=target_project_id, version="1.0", **payload),
    )
    return _three_d_model(model, storage, upload=True)


@router.post("/3d/models/{model_id}/versions", response_model=ThreeDModelResponseSchema)
def create_model_version(
    model_id: int,
    data: ThreeDModelVersionCreateSchema,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    current = load_editable(db, principal, THREE_D_MODELS, model_id)
    model = _save(
        db,
        ThreeDModel(
            user_id=current.user_id,
            project_id=current.project_id,
            name=current.name,
            version=data.version or next_version(current.version),
            extension=data.extension or current.extension,
            size=data.size or current.size,
        ),
    )
    return _three_d_model(model, storage, upload=True)


@router.put("/3d/models/{model_id}", response_model=ThreeDModelResponseSchema)
def update_model(
    model_id: int,
    data: ThreeDModelUpdateSchema,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    model = load_editable(db, principal, THREE_D_MODELS, model_id)
    model.name = data.name
    db.commit()
    return _three_d_model(model, storage)


@router.delete("/3d/models/{model_id}", response_model=ThreeDModelResponseSchema)
def delete_model(
    model_id: int,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    model = load_removable(db, principal, THREE_D_MODELS, model_id)
    response = ThreeDModelResponseSchema.model_validate(model)
    _remove(db, storage, model)
    return response


# --- renders (created by blender-render jobs) ---------------------------------------------------


@router.get("/3d/renders", response_model=Page[ThreeDRenderResponseSchema])
def get_renders(
    params: PageParams = Depends(),
    project_id: int | None = None,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    all_sizes = get_object_sizes(storage)

    def _serialize(render) -> ThreeDRenderResponseSchema:
        row = ThreeDRenderResponseSchema.model_validate(render)
        row.size_bytes = prefix_size_bytes(all_sizes, render.storage_prefix)
        return row

    return _list(db, principal, RENDERS, params, _serialize, project_id=project_id)


@router.get("/3d/renders/{render_id}", response_model=ThreeDRenderResponseSchema)
def get_render(
    render_id: int,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    from xgpu.workloads.outputs import read_published_manifest_by_ids

    render = load_readable(db, principal, RENDERS, render_id)
    data = ThreeDRenderResponseSchema.model_validate(render)
    data.size_bytes = prefix_size_bytes(get_object_sizes(storage), render.storage_prefix)
    manifest = read_published_manifest_by_ids(storage, render.user_id, render.job_id) if render.job_id else None
    if manifest and manifest.get("files"):
        data.files = [
            StoredFile(key=entry["key"], url=storage.presign_get(entry["key"]))
            for entry in manifest["files"]
            if entry.get("key")
        ]
    else:
        data.files = _files(storage, render.storage_prefix)
    return data


@router.put("/3d/renders/{render_id}", response_model=ThreeDRenderResponseSchema)
def update_render(
    render_id: int,
    data: ThreeDRenderUpdateSchema,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
):
    render = load_editable(db, principal, RENDERS, render_id)
    render.name = data.name
    db.commit()
    return ThreeDRenderResponseSchema.model_validate(render)


@router.delete("/3d/renders/{render_id}", response_model=ThreeDRenderResponseSchema)
def delete_render(
    render_id: int,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    render = load_removable(db, principal, RENDERS, render_id)
    response = ThreeDRenderResponseSchema.model_validate(render)
    _remove(db, storage, render)
    return response


# --- AI models ----------------------------------------------------------------------------------


def get_hf_client(request: Request) -> HuggingFaceClient:
    """Return the configured Hugging Face adapter (overrideable in tests via ``app.state.hf_client``)."""
    client = getattr(request.app.state, "hf_client", None)
    return client if client is not None else HttpHuggingFaceClient()


def _ai_model(model: AiModel, principal: Principal, storage: Storage, db: Session) -> AiModelResponseSchema:
    data = AiModelResponseSchema.model_validate(model)
    data.size_bytes = prefix_size_bytes(get_object_sizes(storage), model.storage_prefix)
    data.files = _files(storage, model.storage_prefix)
    if can_edit(principal, model, db=db):
        data.upload = UploadPolicy(**storage.presign_post(model.storage_prefix))
    return data


@router.get("/ai/models", response_model=Page[AiModelResponseSchema])
def get_ai_models(
    params: PageParams = Depends(),
    project_id: int | None = None,
    architecture: str | None = Query(default=None, max_length=32),
    task: str | None = Query(default=None, max_length=64),
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    if project_id is not None:
        require_project_access(db, principal, project_id, write=False)
    try:
        norm_arch = normalize_architecture(architecture)
        norm_task = normalize_task(task)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    query = visible(db, principal, AI_MODELS, project_id=project_id)
    if norm_arch:
        query = query.filter(AiModel.architecture == norm_arch)
    if norm_task:
        query = query.filter(AiModel.task == norm_task)
    all_sizes = get_object_sizes(storage)

    def _serialize(model: AiModel) -> AiModelResponseSchema:
        row = AiModelResponseSchema.model_validate(model)
        row.size_bytes = prefix_size_bytes(all_sizes, model.storage_prefix)
        return row

    return paginate(query, params, AiModel.id, _serialize)


@router.get("/ai/models/taxonomy", response_model=AiModelTaxonomyResponseSchema)
def get_ai_model_taxonomy(
    project_id: int | None = None,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
):
    """Canonical AI model architecture families (LLM, dLLM, LNN, SSM, VLM, Diffusion, ...) & tasks with live counts."""
    if project_id is not None:
        require_project_access(db, principal, project_id, write=False)
    rows = visible(db, principal, AI_MODELS, project_id=project_id).all()
    arch_counts: dict[str, int] = {}
    task_counts: dict[str, int] = {}
    for row in rows:
        a = row.architecture or "OTHER"
        t = row.task or "other"
        arch_counts[a] = arch_counts.get(a, 0) + 1
        task_counts[t] = task_counts.get(t, 0) + 1
    return AiModelTaxonomyResponseSchema(
        total=len(rows),
        architectures=[TaxonomyOptionSchema(**item, count=arch_counts.get(item["value"], 0)) for item in ARCHITECTURES_CATALOG],
        tasks=[TaxonomyOptionSchema(**item, count=task_counts.get(item["value"], 0)) for item in TASKS_CATALOG],
    )


@router.get("/ai/models/huggingface/search", response_model=HuggingFaceSearchResponseSchema)
def search_ai_models_on_huggingface(
    q: str = Query(default="", max_length=120, description="Search query (model name, owner, or keyword)"),
    task: str | None = Query(default=None, max_length=64, description="Optional Hugging Face pipeline_tag filter"),
    limit: int = Query(default=12, ge=1, le=30),
    x_hf_token: str | None = Header(default=None, alias="X-HF-Token"),
    _principal: Principal = Depends(require_principal("models:read")),
    hf_client: HuggingFaceClient = Depends(get_hf_client),
):
    """Search Hugging Face Hub models for interactive selection before pulling into xGPU storage."""
    items = search_huggingface_models(hf_client, query=q, task=task, limit=limit, hf_token=x_hf_token)
    return HuggingFaceSearchResponseSchema(
        items=[HuggingFaceModelSummarySchema.model_validate(item) for item in items]
    )


@router.post("/ai/models/pull-huggingface", response_model=HuggingFacePullResponseSchema)
def pull_ai_model_from_huggingface(
    data: HuggingFacePullCreateSchema,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
    hf_client: HuggingFaceClient = Depends(get_hf_client),
):
    """Create an AI model and pull a Hugging Face Hub repository directly into object storage."""
    target_project_id = data.project_id if data.project_id is not None else principal.project_id
    enforce_storage_quota(db, principal, storage, project_id=target_project_id)
    model, pull = start_huggingface_pull(
        db,
        principal,
        storage,
        repo_id=data.repo_id,
        name=data.name,
        revision=data.revision,
        is_public=data.is_public,
        project_id=data.project_id,
        allow_patterns=data.allow_patterns or None,
        ignore_patterns=data.ignore_patterns or None,
        hf_token=data.hf_token,
        background=data.background,
        hf_client=hf_client,
        architecture=data.architecture,
        task=data.task,
        tags=data.tags,
    )
    return HuggingFacePullResponseSchema(
        model=_ai_model(model, principal, storage, db),
        pull=AiModelPullResponseSchema.model_validate(pull),
    )


@router.get("/ai/models/pulls/{pull_id}", response_model=AiModelPullResponseSchema)
def get_ai_model_pull(
    pull_id: str,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
):
    """Poll status and download progress for a Hugging Face model pull."""
    return AiModelPullResponseSchema.model_validate(get_huggingface_pull(db, principal, pull_id))


@router.get("/ai/models/{model_id}/pulls", response_model=list[AiModelPullResponseSchema])
def get_ai_model_pulls(
    model_id: int,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
):
    """List recent Hugging Face Hub pulls for an AI model."""
    return [AiModelPullResponseSchema.model_validate(p) for p in list_model_pulls(db, principal, model_id)]


@router.get("/ai/models/{model_id}", response_model=AiModelResponseSchema)
def get_ai_model(
    model_id: int,
    principal: Principal = Depends(require_principal("models:read")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    return _ai_model(load_readable(db, principal, AI_MODELS, model_id), principal, storage, db)


@router.post("/ai/models", response_model=AiModelResponseSchema)
def create_ai_model(
    data: AiModelCreateSchema,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    target_project_id = data.project_id if data.project_id is not None else principal.project_id
    require_project_access(db, principal, target_project_id, write=True)
    enforce_storage_quota(db, principal, storage, project_id=target_project_id)
    try:
        arch, task_name = resolve_model_taxonomy(
            name=data.name,
            architecture=data.architecture,
            task=data.task,
            tags=data.tags,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    payload = data.model_dump(exclude={"project_id", "architecture", "task"})
    model = _save(
        db,
        AiModel(
            user_id=_owner_user_id(principal),
            project_id=target_project_id,
            architecture=arch,
            task=task_name,
            **payload,
        ),
    )
    return _ai_model(model, principal, storage, db)


@router.put("/ai/models/{model_id}", response_model=AiModelResponseSchema)
def update_ai_model(
    model_id: int,
    data: AiModelUpdateSchema,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    model = load_editable(db, principal, AI_MODELS, model_id)
    changes = data.model_dump(exclude_unset=True, exclude_none=True)
    try:
        if "architecture" in changes:
            changes["architecture"] = normalize_architecture(changes["architecture"]) or "OTHER"
        if "task" in changes:
            changes["task"] = normalize_task(changes["task"]) or "other"
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    for field, value in changes.items():
        setattr(model, field, value)
    db.commit()
    return _ai_model(model, principal, storage, db)


@router.delete("/ai/models/{model_id}", response_model=AiModelResponseSchema)
def delete_ai_model(
    model_id: int,
    principal: Principal = Depends(require_principal("models:write")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    model = load_removable(db, principal, AI_MODELS, model_id)
    response = AiModelResponseSchema.model_validate(model)
    _remove(db, storage, model)
    return response


# Dataset & DatasetVersion routes live in xgpu.catalog.api_datasets.
router.include_router(datasets_router)
