from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from xgpu.compute.lifecycle import NodeLifecycleState
from xgpu.compute.models import ServerStatus, ServerType, WorkerType
from xgpu.identity.models import UserRole
from xgpu.scheduling.selectors import PoolAccessPolicy, PoolWorkloadKind, TaintEffect


class TaintSchema(BaseModel):
    key: str = Field(min_length=1, max_length=128)
    value: str | None = Field(default=None, max_length=255)
    effect: TaintEffect = TaintEffect.NO_SCHEDULE


class TolerationSchema(BaseModel):
    key: str = Field(default="", max_length=128)
    operator: Literal["Equal", "Exists"] = "Equal"
    value: str | None = Field(default=None, max_length=255)
    effect: TaintEffect | None = None


class ComputePoolCreateSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    description: str | None = Field(default=None, max_length=500)
    workload_kind: PoolWorkloadKind = PoolWorkloadKind.GENERAL
    region: str = Field(default="default", min_length=1, max_length=64)
    labels: dict[str, str] = Field(default_factory=dict)
    taints: list[TaintSchema] = Field(default_factory=list)
    access_policy: PoolAccessPolicy = PoolAccessPolicy.OPEN
    server_ids: list[int] = Field(
        default_factory=list,
        max_length=256,
        description="Optional compute node IDs to assign atomically to the new pool",
    )
    preferred_subnet: str | None = Field(
        default=None,
        max_length=64,
        description="Optional CIDR subnet pinned as preferred_subnet on assigned nodes",
    )


class ComputePoolUpdateSchema(BaseModel):
    description: str | None = Field(default=None, max_length=500)
    workload_kind: PoolWorkloadKind | None = None
    region: str | None = Field(default=None, min_length=1, max_length=64)
    labels: dict[str, str] | None = None
    taints: list[TaintSchema] | None = None
    access_policy: PoolAccessPolicy | None = None


class ComputePoolAssignNodesSchema(BaseModel):
    """Merge one or more compute nodes into an existing ComputePool atomically."""

    server_ids: list[int] = Field(min_length=1, max_length=256)
    preferred_subnet: str | None = Field(
        default=None,
        max_length=64,
        description="Optional CIDR subnet pinned as preferred_subnet on merged nodes",
    )


class ComputePoolMergeSchema(BaseModel):
    """Merge all nodes from ``source_pool_id`` into the target ComputePool."""

    source_pool_id: int
    delete_source: bool = Field(
        default=True,
        description="Delete the now-empty source pool after moving its nodes into the target pool",
    )


class PoolNodeSummarySchema(BaseModel):
    """Compact summary of a node belonging to a ComputePool (for pool overview & network view)."""

    id: int
    name: str
    status: ServerStatus
    site: str
    address: str | None = None
    public_ip: str | None = None
    preferred_subnet: str | None = None
    gpu: list | dict | None = None
    network_interfaces: list[dict] | None = None
    capabilities: list[str] | None = None

    model_config = {"from_attributes": True}


class ComputePoolAccessCreateSchema(BaseModel):
    user_id: int | None = None
    role: UserRole | None = None
    allow_submit: bool = True


class ComputePoolAccessSchema(BaseModel):
    id: int
    pool_id: int
    user_id: int | None = None
    role: UserRole | None = None
    allow_submit: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class ComputePoolResponseSchema(BaseModel):
    id: int
    name: str
    description: str | None = None
    owner_id: int | None = None
    workload_kind: PoolWorkloadKind
    region: str
    labels: dict[str, str] | None = None
    taints: list[dict] | None = None
    access_policy: PoolAccessPolicy
    server_ids: list[int] = Field(default_factory=list)
    nodes: list[PoolNodeSummarySchema] = Field(default_factory=list)
    fabrics: list[dict] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class ServerCreateSchema(BaseModel):
    name: str
    type: ServerType
    worker_type: WorkerType | None = None
    description: str
    is_shared: bool = False
    tasks_limit: int = 1
    pool_id: int | None = None
    region: str | None = Field(default=None, max_length=64)
    labels: dict[str, str] | None = None
    taints: list[TaintSchema] | None = None
    capabilities: list[str] | None = None


class ServerUpdateSchema(BaseModel):
    name: str | None = None
    type: ServerType | None = None
    worker_type: WorkerType | None = None
    description: str | None = None
    is_shared: bool | None = None
    tasks_limit: int | None = None
    pool_id: int | None = None
    region: str | None = Field(default=None, max_length=64)
    labels: dict[str, str] | None = None
    taints: list[TaintSchema] | None = None
    capabilities: list[str] | None = None


class ActiveWorkloadSchema(BaseModel):
    """An attempt the node holds now (assigned, running or checkpointing)."""

    attempt_id: int
    job_id: str
    task_index: int
    workload_type: str
    status: str
    progress: float = 0.0
    allocated_gpu_uuids: list[str] = Field(default_factory=list)
    allocated_cpu_cores: float = 0.0
    allocated_ram_mb: int = 0


class ServerResponseSchema(BaseModel):
    id: int
    user_id: int
    name: str
    gpu: list | dict | None
    cpu: dict | None
    ram: str | None = "0"
    type: ServerType
    worker_type: WorkerType | None
    description: str
    status: ServerStatus
    lifecycle_state: NodeLifecycleState = NodeLifecycleState.SCHEDULABLE
    lifecycle_reason: str | None = None
    lifecycle_updated_at: datetime | None = None
    drain_deadline_at: datetime | None = None
    is_shared: bool
    tasks_limit: int
    site: str
    region: str | None = None
    pool_id: int | None = None
    pool_name: str | None = None
    labels: dict | None = None
    taints: list[dict] | None = None
    capabilities: list[str] | None = None
    reported_capabilities: list[str] | None = None
    capabilities_override: list[str] | None = None
    address: str | None = None
    public_ip: str | None = None
    network_interfaces: list[dict] | None = None
    preferred_subnet: str | None = None
    last_heartbeat_at: datetime | None = None
    agent_version: str | None = None
    latest_agent_version: str | None = None
    update_available: bool = False
    desktop_version: str | None = None
    latest_desktop_version: str | None = None
    desktop_update_available: bool = False
    agent_runner: str | None = None
    # live: the agent's latest heartbeat sample (cpu_percent, ram_percent, gpus[] with
    # utilization, memory_used, temperature_c) and the attempts the node holds now
    last_metrics: dict | None = None
    active_workloads: list[ActiveWorkloadSchema] = Field(default_factory=list)
    # result verification record: checks of this node's output on other nodes
    checks_passed: int = 0
    checks_failed: int = 0
    reputation: float = 0.5
    external_plugin_id: str | None = None
    external_uid: str | None = None
    external_resource_version: str | None = None
    management_mode: str = "execution"
    last_observed_at: datetime | None = None

    model_config = {"from_attributes": True}


class ServerWithTokenSchema(ServerResponseSchema):
    """Returned only when a token is issued (creation, rotation): the one time it is visible."""

    token: str


class NetworkPreferenceUpdateSchema(BaseModel):
    server_ids: list[int] = Field(min_length=1, max_length=256)
    preferred_subnet: str | None = Field(default=None, max_length=64)


class ServerCapabilitiesUpdateSchema(BaseModel):
    """Replace, incrementally modify, or reset a compute node's workload capabilities."""

    capabilities: list[str] | None = Field(
        default=None,
        max_length=64,
        description="Full replacement list of workload capabilities (sets an operator override)",
    )
    add: list[str] | None = Field(
        default=None,
        max_length=64,
        description="Workload capabilities to add to the node's current effective list",
    )
    remove: list[str] | None = Field(
        default=None,
        max_length=64,
        description="Workload capabilities to remove from the node's current effective list",
    )
    reset_to_agent: bool = Field(
        default=False,
        description="Clear operator override and revert to the node agent's last reported capabilities",
    )


class CapabilityCatalogItemSchema(BaseModel):
    name: str
    label: str
    category: Literal["AI", "RENDER", "GENERAL"]
    description: str
    internal: bool = False


class ServerAvailabilityResponseSchema(BaseModel):
    """Counts of ONLINE, schedulable workers accessible to the caller, overall and per workload capability."""

    online_workers: int
    capabilities: dict[str, int]


class NodeLifecycleReasonSchema(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class NodeDrainRequestSchema(BaseModel):
    reason: str | None = Field(default=None, max_length=500)
    grace_seconds: int = Field(default=60, ge=0, le=3600)


class NodeQuarantineRequestSchema(BaseModel):
    reason: str = Field(min_length=1, max_length=500)
    drain_active: bool = True
    grace_seconds: int = Field(default=60, ge=0, le=3600)


class NodeUnquarantineRequestSchema(BaseModel):
    reason: str | None = Field(default=None, max_length=500)
    schedulable: bool = False


class ServerVerificationRecordSchema(BaseModel):
    """A verified or rejected attempt executed by a compute node, with the rejection reason."""

    attempt_id: int
    task_id: int
    job_id: str
    workload_type: str
    status: str
    verification: str
    error: str | None = None
    finished_at: datetime | None = None


class ServerProvisionCreateSchema(BaseModel):
    """Request to remotely install/pre-warm a runtime, host tools, pull an image, verify tools, or upgrade the agent."""

    kind: Literal[
        "python_runtime",
        "docker_image",
        "verify_tools",
        "install_tools",
        "agent_upgrade",
        "desktop_upgrade",
    ] = "python_runtime"
    preset: Literal["ai-default", "custom"] | None = Field(
        default="ai-default",
        description="For python_runtime: 'ai-default' includes torch + AI_PACKAGES, 'custom' installs only packages",
    )
    python_version: str | None = Field(default=None, max_length=16)
    torch_version: str | None = Field(default=None, max_length=32)
    packages: list[str] = Field(default_factory=list, max_length=64)
    image: str | None = Field(default=None, max_length=300)
    tools: list[str] = Field(default_factory=list, max_length=32)
    version: str | None = Field(default=None, max_length=64, description="Target xgpu-agent version ('latest' or 'v0.19.0')")


class ServerProvisionResponseSchema(BaseModel):
    id: str
    server_id: int
    user_id: int | None = None
    kind: str
    spec: dict
    status: str
    log_tail: str | None = None
    result: dict | None = None
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None

    model_config = {"from_attributes": True}
