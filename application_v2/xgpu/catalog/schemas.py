from datetime import datetime

from pydantic import BaseModel, Field, model_validator

_ORM = {"protected_namespaces": (), "from_attributes": True}


class StoredFile(BaseModel):
    key: str
    url: str


class UploadPolicy(BaseModel):
    """Browser form upload (POST multipart) for any file under the object's prefix."""

    url: str
    fields: dict


# --- 3D models ----------------------------------------------------------------------------------


class ThreeDModelCreateSchema(BaseModel):
    name: str = Field(min_length=1)
    extension: str = Field(min_length=1, pattern=r"^[A-Za-z0-9]+$")
    size: str
    project_id: int | None = None


class ThreeDModelVersionCreateSchema(BaseModel):
    """A new file for an existing model; omitted fields are taken from the current version."""

    version: str | None = Field(default=None, pattern=r"^\d+\.\d+$")
    extension: str | None = Field(default=None, pattern=r"^[A-Za-z0-9]+$")
    size: str | None = None


class ThreeDModelUpdateSchema(BaseModel):
    name: str = Field(min_length=1)


class ThreeDModelResponseSchema(BaseModel):
    id: int
    user_id: int
    project_id: int | None = None
    name: str
    extension: str
    size: str
    size_bytes: int | None = None
    path: str
    version: str
    download_url: str | None = None
    upload_url: str | None = None  # presigned PUT, only right after the row is created
    preview_url: str | None = None  # browser-viewable 3D model URL (native glb/obj/stl/ply/splat or exported preview.glb)
    preview_extension: str | None = None

    model_config = _ORM


class ModelPreviewJobSchema(BaseModel):
    job_id: str
    status: str
    model_id: int


# --- AI models ----------------------------------------------------------------------------------


class AiModelCreateSchema(BaseModel):
    name: str = Field(min_length=1)
    is_public: bool = False
    project_id: int | None = None
    architecture: str | None = Field(default=None, max_length=32, description="Model family (LLM, DLLM, LNN, SSM, VLM, DIFFUSION, AUDIO, EMBEDDING, OTHER; omit for auto-detect)")
    task: str | None = Field(default=None, max_length=64, description="Primary use case (text-generation, text-to-image, image-text-to-text, ...; omit for auto-detect)")
    tags: list[str] | None = Field(default=None, max_length=24)


class AiModelUpdateSchema(BaseModel):
    name: str | None = Field(default=None, min_length=1)
    is_public: bool | None = None
    architecture: str | None = Field(default=None, max_length=32)
    task: str | None = Field(default=None, max_length=64)
    tags: list[str] | None = Field(default=None, max_length=24)


class AiModelResponseSchema(BaseModel):
    id: int
    user_id: int
    project_id: int | None = None
    name: str
    path: str
    is_public: bool
    architecture: str = "OTHER"
    task: str = "other"
    tags: list[str] | None = None
    size_bytes: int | None = None
    files: list[StoredFile] | None = None
    upload: UploadPolicy | None = None  # only for the owner / project writer

    model_config = _ORM


class TaxonomyOptionSchema(BaseModel):
    value: str
    label: str
    description: str
    count: int = 0


class AiModelTaxonomyResponseSchema(BaseModel):
    total: int
    architectures: list[TaxonomyOptionSchema]
    tasks: list[TaxonomyOptionSchema]


class HuggingFacePullCreateSchema(BaseModel):
    repo_id: str = Field(
        min_length=1,
        max_length=200,
        description="Hugging Face model repository ID (e.g. 'Qwen/Qwen2.5-0.5B-Instruct' or 'sshleifer/tiny-gpt2')",
    )
    name: str | None = Field(default=None, min_length=1, max_length=200)
    revision: str = Field(default="main", min_length=1, max_length=128)
    is_public: bool = False
    project_id: int | None = None
    allow_patterns: list[str] = Field(default_factory=list, max_length=32)
    ignore_patterns: list[str] = Field(default_factory=list, max_length=32)
    architecture: str | None = Field(default=None, max_length=32)
    task: str | None = Field(default=None, max_length=64)
    tags: list[str] | None = Field(default=None, max_length=24)
    hf_token: str | None = Field(
        default=None,
        max_length=512,
        description="Optional Hugging Face access token for gated/private repos (never stored or logged)",
    )
    background: bool = Field(
        default=True,
        description="When true, stream files in the background and return immediately with a pollable pull ID",
    )


class AiModelPullResponseSchema(BaseModel):
    id: str
    model_id: int
    user_id: int
    repo_id: str
    revision: str
    status: str
    files_total: int
    files_done: int
    bytes_downloaded: int
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None

    model_config = _ORM


class HuggingFacePullResponseSchema(BaseModel):
    model: AiModelResponseSchema
    pull: AiModelPullResponseSchema


class HuggingFaceModelSummarySchema(BaseModel):
    repo_id: str
    author: str | None = None
    pipeline_tag: str | None = None
    library_name: str | None = None
    downloads: int = 0
    likes: int = 0
    gated: bool = False
    private: bool = False
    tags: list[str] = Field(default_factory=list)
    last_modified: str | None = None

    model_config = _ORM


class HuggingFaceSearchResponseSchema(BaseModel):
    items: list[HuggingFaceModelSummarySchema]


# --- renders ------------------------------------------------------------------------------------


class ThreeDRenderUpdateSchema(BaseModel):
    name: str = Field(min_length=1)


class ThreeDRenderResponseSchema(BaseModel):
    id: int
    user_id: int
    project_id: int | None = None
    model_id: int | None
    job_id: str | None = None
    name: str
    path: str
    size_bytes: int | None = None
    files: list[StoredFile] | None = None

    model_config = _ORM


# --- datasets -----------------------------------------------------------------------------------


class DatasetCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2_000)
    is_public: bool = False
    project_id: int | None = None


class DatasetUpdateSchema(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2_000)
    is_public: bool | None = None


class DatasetResponseSchema(BaseModel):
    id: int
    user_id: int
    project_id: int | None = None
    name: str
    description: str | None = None
    path: str
    published_prefix: str | None = None
    active_version: int = 0
    manifest_sha256: str | None = None
    is_public: bool
    sealed: bool
    sealed_at: datetime | None = None
    file_count: int = 0
    size_bytes: int | None = None
    job_id: str | None = None
    created_at: datetime
    upload: UploadPolicy | None = None  # only while open, for the owner / project writer

    model_config = _ORM

    @model_validator(mode="after")
    def _use_published_prefix_as_path(self) -> "DatasetResponseSchema":
        if self.published_prefix:
            self.path = self.published_prefix
        return self


class DatasetVersionResponseSchema(BaseModel):
    id: int
    dataset_id: int
    version: int
    parent_version_id: int | None = None
    published_prefix: str
    manifest_sha256: str
    file_count: int
    size_bytes: int
    diff_summary: dict | None = None
    published_at: datetime

    model_config = _ORM


# --- storage usage & capacity -------------------------------------------------------------------


class StorageSectionStatsSchema(BaseModel):
    label: str
    count: int
    size_bytes: int


class StorageCapacitySchema(BaseModel):
    total_bytes: int
    used_bytes: int
    free_bytes: int
    used_percent: float
    source: str


class StorageQuotaStatusSchema(BaseModel):
    scope: str = "none"
    soft_limit_bytes: int | None = None
    hard_limit_bytes: int | None = None
    used_bytes: int = 0
    soft_percent: float | None = None
    hard_percent: float | None = None
    soft_exceeded: bool = False
    hard_exceeded: bool = False


class StorageAlertSchema(BaseModel):
    level: str = "ok"
    warning_threshold_percent: float = 75.0
    critical_threshold_percent: float = 85.0
    reasons: list[str] = Field(default_factory=list)


class StorageStatsResponseSchema(BaseModel):
    sections: dict[str, StorageSectionStatsSchema]
    total_catalog_bytes: int
    bucket_used_bytes: int
    capacity: StorageCapacitySchema | None = None
    quota: StorageQuotaStatusSchema = Field(default_factory=StorageQuotaStatusSchema)
    alert: StorageAlertSchema = Field(default_factory=StorageAlertSchema)
    reclaimable_bytes: int = 0
    reclaimable_count: int = 0


class CleanupCategorySchema(BaseModel):
    category: str
    label: str
    count: int
    size_bytes: int
    sample_keys: list[str] = Field(default_factory=list)


class CleanupSampleSchema(BaseModel):
    key: str
    size_bytes: int
    category: str
    last_modified: str | None = None


class StorageCleanupPreviewSchema(BaseModel):
    scope: str
    min_age_hours: float
    include_failed_jobs: bool
    total_count: int
    total_bytes: int
    categories: list[CleanupCategorySchema]
    samples: list[CleanupSampleSchema]


class StorageCleanupRequestSchema(BaseModel):
    min_age_hours: float = Field(default=24.0, ge=0.0, le=8760.0)
    include_failed_jobs: bool = True
    categories: list[str] | None = Field(default=None, description="Subset of stale categories to clean")
    dry_run: bool = False


class StorageCleanupResultSchema(BaseModel):
    dry_run: bool
    deleted_count: int
    reclaimed_bytes: int
    candidate_count: int
    candidate_bytes: int
    categories: list[CleanupCategorySchema]
    samples: list[CleanupSampleSchema]
