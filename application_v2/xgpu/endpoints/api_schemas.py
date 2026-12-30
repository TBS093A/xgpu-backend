"""Pydantic request and response schemas for inference endpoints and OpenAI-compatible routes."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from xgpu.endpoints.models import EndpointRequest

MAX_BODY_BYTES = 4 * 1024 * 1024  # a request or an answer (base64 images fit)
POLL_SECONDS = 0.05
MAX_CLAIM_WAIT = 25  # below the agent's HTTP timeout


def _small(value: Any, what: str) -> Any:
    if len(json.dumps(value)) > MAX_BODY_BYTES:
        raise ValueError(f"{what} is larger than {MAX_BODY_BYTES // 2**20} MiB")
    return value


class EndpointCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    project_id: int | None = Field(
        default=None, description="Owning project (defaults to the service account's project); members share it"
    )
    params: dict[str, Any] = Field(
        description="inference-server params: ai_model_id, task, device, runtime, tensor_parallel_size"
    )
    min_replicas: int = Field(
        default=0, ge=0, le=10, description="0: scale to zero when idle"
    )
    max_replicas: int = Field(default=1, ge=1, le=10)
    target_backlog: int = Field(
        default=8,
        ge=1,
        le=1_000,
        description="Open requests per replica before scaling up",
    )
    idle_seconds: int = Field(
        default=600,
        ge=30,
        le=7 * 24 * 3600,
        description="Scale down after this long idle",
    )

    @model_validator(mode="after")
    def _replicas(self):
        if self.min_replicas > self.max_replicas:
            raise ValueError("min_replicas must be <= max_replicas")
        return self


class EndpointRevisionSchema(BaseModel):
    id: str
    endpoint_id: str
    revision_number: int
    runtime_id: str
    traffic_weight: int
    state: str
    params: dict[str, Any]
    replicas: list[str]
    created_at: datetime
    activated_at: datetime | None


class EndpointRevisionCreateSchema(BaseModel):
    params: dict[str, Any] = Field(
        description="Overrides or full inference-server params (e.g. new ai_model_id or runtime='vllm')"
    )


class TrafficWeightsSchema(BaseModel):
    weights: dict[str, int] = Field(description="Map of revision_id -> weight (0..100), summing to 100")


class RollbackSchema(BaseModel):
    target_revision_id: str


class EndpointApiKeyCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    rpm_limit: int | None = Field(default=None, ge=1, le=100_000)
    ttl_seconds: int | None = Field(default=None, ge=60, le=31_536_000)


class EndpointApiKeySchema(BaseModel):
    id: str
    endpoint_id: str
    name: str
    key_prefix: str
    scopes: list[str]
    rpm_limit: int | None = None
    request_count: int = 0
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class EndpointApiKeyCreatedSchema(EndpointApiKeySchema):
    api_key: str  # raw xgpu_ep_... secret, returned once at creation/rotation


class OpenAiModelSchema(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "xgpu"
    xgpu_endpoint_id: str
    runtime: str
    task: str
    ready: bool
    replicas: int


class OpenAiModelListSchema(BaseModel):
    object: str = "list"
    data: list[OpenAiModelSchema]


class ReplicaNodeStatusSchema(BaseModel):
    task_id: int
    rank: int
    server_id: int | None = None
    server_name: str | None = None
    status: str
    progress: float = 0.0
    ready: bool = False
    stage: str | None = None


class ReplicaStatusSchema(BaseModel):
    job_id: str
    revision_id: str | None = None
    status: str
    progress: float = 0.0
    ready: bool = False
    nodes: list[ReplicaNodeStatusSchema] = Field(default_factory=list)


class EndpointMetricsSchema(BaseModel):
    sample_count: int = 0
    done_count: int = 0
    error_count: int = 0
    error_rate: float = 0.0
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    avg_tokens_per_second: float | None = None
    peak_tokens_per_second: float | None = None
    avg_decode_tokens_per_second: float | None = None
    avg_inter_token_latency_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    peak_vram_mb: int | None = None


class EndpointSchema(BaseModel):
    id: str
    user_id: int
    project_id: int | None = None
    name: str
    params: dict
    min_replicas: int
    max_replicas: int
    target_backlog: int
    idle_seconds: int
    created_at: datetime
    last_request_at: datetime | None
    replicas: list[str]  # ids of the active replica jobs
    replica_statuses: list[ReplicaStatusSchema] = Field(default_factory=list)
    is_loading: bool = False
    loading_progress: float = 1.0
    open_requests: int
    metrics: EndpointMetricsSchema = Field(default_factory=EndpointMetricsSchema)
    revisions: list[EndpointRevisionSchema] = Field(default_factory=list)


class InvokeSchema(BaseModel):
    input: dict[str, Any] = Field(
        description="e.g. {'prompt': ...}, {'text': ...} or {'image_base64': ...}"
    )
    wait_seconds: float = Field(default=60, ge=0, le=180)
    routing_key: str | None = Field(default=None, max_length=128)

    @field_validator("input")
    @classmethod
    def _input_size(cls, value: dict) -> dict:
        return _small(value, "input")


class RequestSchema(BaseModel):
    id: str
    status: str
    revision_id: str | None = None
    output: Any = None
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None

    @classmethod
    def of(cls, request: EndpointRequest) -> RequestSchema:
        return cls(
            id=request.id,
            status=request.status.value,
            revision_id=request.revision_id,
            output=request.output,
            error=request.error,
            created_at=request.created_at,
            finished_at=request.finished_at,
        )


class TextCompletionCreateSchema(BaseModel):
    model: str = Field(min_length=1, max_length=200, description="Endpoint id or readable endpoint name")
    prompt: str | list[str]
    stream: bool = False
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stop: str | list[str] | None = None
    wait_seconds: float = Field(default=300.0, ge=0.0, le=600.0)
    routing_key: str | None = Field(default=None, max_length=128)


class ChatMessageSchema(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(max_length=100_000)


class ChatCompletionCreateSchema(BaseModel):
    model: str = Field(min_length=1, max_length=200, description="Endpoint id or readable endpoint name")
    messages: list[ChatMessageSchema] = Field(min_length=1, max_length=256)
    stream: bool = False
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    wait_seconds: float = Field(default=300.0, ge=0.0, le=600.0)
    routing_key: str | None = Field(default=None, max_length=128)


class EmbeddingsCreateSchema(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    input: str | list[str]
    wait_seconds: float = Field(default=30.0, ge=0.0, le=120.0)
    routing_key: str | None = Field(default=None, max_length=128)


class ImageGenerationOpenAiSchema(BaseModel):
    model: str = Field(min_length=1, max_length=256)
    prompt: str = Field(min_length=1, max_length=4000)
    n: int = Field(default=1, ge=1, le=8)
    size: str = Field(default="512x512")
    response_format: str = Field(default="url", description="url | b64_json")
    steps: int | None = Field(default=None, ge=1, le=100)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    wait_seconds: float = Field(default=120.0, ge=0.0, le=300.0)


class ClaimSchema(BaseModel):
    limit: int = Field(default=4, ge=1, le=64)
    wait_seconds: float = Field(default=20, ge=0, le=MAX_CLAIM_WAIT)


class AnswerSchema(BaseModel):
    id: str
    output: Any = None
    error: str | None = Field(default=None, max_length=10_000)

    @field_validator("output")
    @classmethod
    def _output_size(cls, value: Any) -> Any:
        return _small(value, "output")


class AnswersSchema(BaseModel):
    answers: list[AnswerSchema] = Field(max_length=64)


class StreamChunkSchema(BaseModel):
    request_id: str
    tokens: list[str] = Field(default_factory=list, max_length=256)
    done: bool = False
    error: str | None = Field(default=None, max_length=10_000)
