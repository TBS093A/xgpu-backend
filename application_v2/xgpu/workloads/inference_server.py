"""A replica of an inference endpoint: one long-running task (or multi-node gang) serving an AI model.

Internal: the reconciler starts and cancels these jobs (``xgpu.endpoints``), users create
endpoints instead. Single-host replicas download the model into /work/in/model and relay
requests into /work/in/requests and answers out of /work/out/responses (``Assignment.relay``).
Multi-node replicas (``nodes > 1``) run as a single gang on one site: rank 0 holds the
request relay and coordinates either Pipeline Parallelism (capacity-weighted layer sharding
across heterogeneous hosts) or Tensor Parallelism (intra-layer sharding via ``tp_plan="auto"``
or vLLM/SGLang distributed executors).
"""

from __future__ import annotations

import enum
from pathlib import Path
from typing import Literal

from pydantic import Field

from xgpu.authz.policy import AI_MODELS, can_read
from xgpu.catalog.models import AiModel
from xgpu.config import get_settings
from xgpu.workloads.ai import (
    MODEL_DIR,
    OFFLINE_ENV,
    AiModelParams,
    AiModelWorkload,
    python_command,
)
from xgpu.workloads.base import (
    WORK_IN,
    WORK_OUT,
    Assignment,
    AssignmentContext,
    GroupSpec,
    TaskSpec,
    WorkloadError,
    register,
)
from xgpu.workloads.inputs import CHECKPOINTS, folder_files, folder_inputs
from xgpu.workloads.python_runtime import python_runtime
from xgpu.workloads.script_runner import torchrun_inline_command
from xgpu.workloads.sharding import (
    InterconnectKind,
    ShardingStrategy,
    build_shard_plan,
    peer_capacities_from_peers,
    read_model_architecture_info,
    select_shard_files,
)

REQUESTS_DIR = f"{WORK_IN}/requests"
RESPONSES_DIR = f"{WORK_OUT}/responses"
DRAFT_MODEL_DIR = f"{WORK_IN}/draft_model"


class EndpointTask(str, enum.Enum):
    TEXT_GENERATION = "text-generation"
    EMBEDDINGS = "embeddings"
    CAPTION = "caption"
    OCR = "ocr"
    CLASSIFICATION = "classification"


class InferenceServerParams(AiModelParams):
    task: EndpointTask
    runtime: str = Field(
        default="simple-transformers",
        description="Serving runtime: llama-cpp | vllm | sglang | tgi | triton | simple-transformers",
    )
    sharding_strategy: ShardingStrategy = Field(
        default=ShardingStrategy.NONE,
        description=(
            "Model sharding across hosts/GPUs: 'none' (single host), "
            "'pipeline' (split across layers, works on heterogeneous GPUs & LAN), "
            "'tensor' (split within layers, requires homogeneous low-latency GPUs), "
            "'hybrid' (TP x PP)."
        ),
    )
    nodes: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Number of cooperating hosts forming one replica gang (>1 requires sharding_strategy != 'none').",
    )
    pipeline_parallel_size: int = Field(default=1, ge=1, le=16)
    tensor_parallel_size: int = Field(default=1, ge=1, le=16)
    shard_weights: Literal["auto"] | list[float] = Field(
        default="auto",
        description=(
            "Per-host capacity share for pipeline sharding: 'auto' weights layers by each host's "
            "usable GPU VRAM/RAM, or pass explicit positive shares per node (e.g. [0.65, 0.35])."
        ),
    )
    allow_heterogeneous: bool = Field(
        default=True,
        description="Allow mismatched GPU capacities across gang hosts (always recommended for pipeline; disable for strict homogeneous tensor parallelism).",
    )
    interconnect: InterconnectKind = Field(
        default=InterconnectKind.AUTO,
        description="Inter-host transport: 'auto' (TCP for pipeline, NCCL for tensor), 'tcp', or 'nccl'.",
    )
    gpu_memory_utilization: float = Field(default=0.90, gt=0.1, le=0.98)
    quantization: Literal["auto", "none", "4bit", "8bit"] = Field(
        default="auto",
        description=(
            "Weight quantization for transformers runtime: "
            "'auto' enables 4-bit NF4 when weights exceed GPU VRAM budget, "
            "'none' keeps native bf16/fp16, '4bit'/'8bit' force bitsandbytes."
        ),
    )
    device_map: Literal["auto", "single"] = Field(
        default="auto",
        description=(
            "Model placement for transformers runtime: "
            "'auto' allows multi-GPU/CPU RAM offload via accelerate when needed; "
            "'single' pins all weights to one device."
        ),
    )
    parallel_slots: int = Field(
        default=4,
        ge=1,
        le=32,
        description="Concurrent continuous-batching slots for llama-cpp (llama-server --parallel).",
    )
    context_length: int = Field(
        default=4096,
        ge=512,
        le=131072,
        description="Context window length per slot for llama-cpp (llama-server -c).",
    )
    kv_cache_quant: Literal["f16", "q8_0", "q4_0"] = Field(
        default="q8_0",
        description="KV cache quantization type for llama-cpp (--cache-type-k/v).",
    )
    gguf_file: str | None = Field(
        default=None,
        max_length=256,
        description="Optional specific .gguf filename inside the AI model folder for llama-cpp.",
    )
    draft_ai_model_id: int | None = Field(
        default=None,
        description="Optional smaller GGUF AI model ID for llama-cpp speculative decoding (-md).",
    )
    draft_max: int = Field(
        default=8,
        ge=1,
        le=32,
        description="Maximum draft tokens per speculative decoding step (--draft-max).",
    )
    draft_p_min: float = Field(
        default=0.75,
        gt=0.0,
        le=1.0,
        description="Minimum draft acceptance probability (--draft-p-min).",
    )
    compile_model: bool = Field(
        default=False,
        description="Enable static KV cache + torch.compile(mode='reduce-overhead') in simple-transformers.",
    )
    endpoint_id: str | None = Field(default=None, description="Set by the platform")
    revision_id: str | None = Field(default=None, description="Set by the platform")


def _validate_pipeline_sharding(params: InferenceServerParams) -> None:
    if params.nodes < 2:
        raise WorkloadError("sharding_strategy='pipeline' requires nodes >= 2", status_code=422)
    if params.tensor_parallel_size > 1:
        raise WorkloadError("Use sharding_strategy='hybrid' to combine pipeline and tensor parallelism", status_code=422)
    if params.task != EndpointTask.TEXT_GENERATION:
        raise WorkloadError("Multi-node pipeline sharding currently supports task='text-generation'", status_code=422)


def _validate_tensor_or_hybrid_sharding(params: InferenceServerParams) -> None:
    strategy = params.sharding_strategy
    if params.device.value != "CUDA":
        raise WorkloadError(f"sharding_strategy={strategy.value!r} requires device CUDA", status_code=422)
    if strategy == ShardingStrategy.TENSOR:
        if params.nodes < 2 and params.tensor_parallel_size < 2:
            raise WorkloadError("sharding_strategy='tensor' requires nodes >= 2 or tensor_parallel_size >= 2", status_code=422)
        if isinstance(params.shard_weights, list):
            raise WorkloadError("Tensor parallelism splits layers equally; custom shard_weights apply only to pipeline sharding", status_code=422)
        return
    if params.pipeline_parallel_size < 2 or params.tensor_parallel_size < 2 or params.nodes < 2:
        raise WorkloadError(
            "sharding_strategy='hybrid' requires nodes >= 2, pipeline_parallel_size >= 2, and tensor_parallel_size >= 2",
            status_code=422,
        )


def _validate_sharding_strategy(params: InferenceServerParams) -> None:
    strategy = params.sharding_strategy
    if strategy == ShardingStrategy.NONE:
        if params.nodes > 1 or params.pipeline_parallel_size > 1:
            raise WorkloadError(
                "Set sharding_strategy to 'pipeline', 'tensor', or 'hybrid' when nodes > 1 or pipeline_parallel_size > 1",
                status_code=422,
            )
        return
    if strategy == ShardingStrategy.PIPELINE:
        _validate_pipeline_sharding(params)
        return
    _validate_tensor_or_hybrid_sharding(params)


def _validate_sharding(params: InferenceServerParams, spec) -> None:
    _validate_sharding_strategy(params)
    if isinstance(params.shard_weights, list):
        if len(params.shard_weights) != params.nodes:
            raise WorkloadError(
                f"shard_weights length ({len(params.shard_weights)}) must equal nodes ({params.nodes})",
                status_code=422,
            )
        if any(w <= 0 for w in params.shard_weights):
            raise WorkloadError("Every shard_weights entry must be > 0", status_code=422)
    if params.tensor_parallel_size > 1 and params.nodes == 1 and not spec.supports_tensor_parallel:
        raise WorkloadError(
            f"Runtime {spec.runtime_id!r} does not support single-node tensor_parallel_size={params.tensor_parallel_size}",
            status_code=422,
        )
    if params.tensor_parallel_size > 1 and params.device.value != "CUDA":
        raise WorkloadError("tensor_parallel_size > 1 requires device CUDA", status_code=422)


class InferenceServer(AiModelWorkload):
    name = "inference-server"
    params_model = InferenceServerParams
    internal = True
    description = "A replica of an inference endpoint (started by the platform)."
    script = (Path(__file__).parent / "inference_scripts" / "serve.py").read_text()
    distributed_script = (Path(__file__).parent / "inference_scripts" / "distributed_serve.py").read_text()
    llama_script = (Path(__file__).parent / "inference_scripts" / "llama_serve.py").read_text()

    def validate(self, db, user, raw_params):
        from xgpu.endpoints.runtimes import get_serving_runtime

        params: InferenceServerParams = super().validate(db, user, raw_params)
        try:
            spec = get_serving_runtime(params.runtime)
        except KeyError as exc:
            raise WorkloadError(str(exc), status_code=422) from exc
        _validate_sharding(params, spec)
        if params.draft_ai_model_id is not None:
            if params.runtime != "llama-cpp":
                raise WorkloadError(
                    "draft_ai_model_id (speculative decoding) is only supported with runtime='llama-cpp'",
                    status_code=422,
                )
            draft = db.get(AiModel, params.draft_ai_model_id)
            if draft is None:
                raise WorkloadError("Draft AI model not found", status_code=404)
            if not can_read(db, user, draft, AI_MODELS):
                raise WorkloadError("Not enough permissions for the draft AI model", status_code=403)
        return params

    def resolve(self, db, params: InferenceServerParams, storage) -> dict:
        resolved = super().resolve(db, params, storage)
        if params.draft_ai_model_id is not None:
            draft = db.get(AiModel, params.draft_ai_model_id)
            resolved["_draft_model_prefix"] = draft.storage_prefix
            resolved["_draft_model_files"] = folder_files(
                storage, draft.storage_prefix, "Draft AI model", exclude_prefixes=(f"{CHECKPOINTS}/",)
            )
        if params.nodes > 1:
            arch = read_model_architecture_info(storage, resolved["_model_prefix"], resolved["_model_files"])
            if "num_layers" in arch:
                resolved["_model_num_layers"] = arch["num_layers"]
            if "weight_map" in arch:
                resolved["_model_weight_map"] = arch["weight_map"]
        return resolved

    def requirements(self, params: InferenceServerParams):
        from dataclasses import replace

        base = super().requirements(params)
        if params.device.value == "CUDA":
            per_node_gpus = params.tensor_parallel_size if params.nodes == 1 else (
                params.tensor_parallel_size if params.sharding_strategy == ShardingStrategy.HYBRID else 1
            )
            if per_node_gpus > 1:
                return replace(base, gpu_count=per_node_gpus)
        return base

    def plan(self, params: InferenceServerParams, resolved=None) -> list[GroupSpec]:
        if params.nodes > 1:
            return [
                GroupSpec(
                    tasks=[
                        TaskSpec(spec={"node": rank, "sharding_strategy": params.sharding_strategy.value})
                        for rank in range(params.nodes)
                    ]
                )
            ]
        return [GroupSpec(tasks=[TaskSpec(spec={})])]

    def _build_distributed_context(self, ctx: AssignmentContext, params: InferenceServerParams, stored: dict):
        peers = peer_capacities_from_peers(ctx.peers)
        pp_size = params.nodes if params.sharding_strategy == ShardingStrategy.PIPELINE else params.pipeline_parallel_size
        tp_size = params.nodes if params.sharding_strategy == ShardingStrategy.TENSOR else params.tensor_parallel_size
        shard_plan = build_shard_plan(
            job_id=ctx.job.id,
            peers=peers,
            strategy=params.sharding_strategy,
            pp_size=pp_size,
            tp_size=tp_size,
            requested_weights=params.shard_weights,
            device=params.device.value,
            gpu_memory_utilization=params.gpu_memory_utilization,
            allow_heterogeneous=params.allow_heterogeneous,
            interconnect=params.interconnect,
            num_layers=stored.get("_model_num_layers"),
        )
        rank = ctx.task.rank
        my_shard = next((s for s in shard_plan.shards if s.rank == rank), shard_plan.shards[0])
        model_files = list(stored["_model_files"])
        if params.sharding_strategy == ShardingStrategy.PIPELINE:
            model_files = select_shard_files(
                model_files,
                stored.get("_model_weight_map"),
                rank=rank,
                world_size=shard_plan.world_size,
                layer_start=my_shard.layer_start,
                layer_end=my_shard.layer_end,
            )
        ports = [my_shard.port]
        if rank == 0 and shard_plan.master_port not in ports:
            ports.append(shard_plan.master_port)
        return shard_plan, rank, model_files, {"mode": "site", "ports": ports}

    def build_assignment(self, ctx: AssignmentContext) -> Assignment:
        from xgpu.endpoints.runtimes import get_serving_runtime

        params: InferenceServerParams = self.parse(ctx.job.params)
        stored = ctx.job.params
        spec = get_serving_runtime(params.runtime)
        image = (
            get_settings().inference_image
            if params.runtime == "simple-transformers"
            else spec.image_ref
        )

        model_files = list(stored["_model_files"])
        network = None
        shard_plan = None
        rank = 0
        if params.nodes > 1:
            shard_plan, rank, model_files, network = self._build_distributed_context(ctx, params, stored)

        args = {
            "task": params.task.value,
            "runtime": params.runtime,
            "sharding_strategy": params.sharding_strategy.value,
            "pipeline_parallel_size": shard_plan.pp_size if shard_plan else params.pipeline_parallel_size,
            "tensor_parallel_size": shard_plan.tp_size if shard_plan else params.tensor_parallel_size,
            "gpu_memory_utilization": params.gpu_memory_utilization,
            "quantization": params.quantization,
            "device_map": params.device_map,
            "parallel_slots": params.parallel_slots,
            "context_length": params.context_length,
            "kv_cache_quant": params.kv_cache_quant,
            "gguf_file": params.gguf_file,
            "draft_max": params.draft_max,
            "draft_p_min": params.draft_p_min,
            "compile_model": params.compile_model,
            "model": MODEL_DIR,
            "device": params.device.value,
            "requests": REQUESTS_DIR,
            "responses": RESPONSES_DIR,
        }
        inputs = folder_inputs(ctx.storage, stored["_model_prefix"], model_files, MODEL_DIR)
        if stored.get("_draft_model_prefix") and stored.get("_draft_model_files"):
            args["draft_model"] = DRAFT_MODEL_DIR
            inputs = inputs + folder_inputs(
                ctx.storage, stored["_draft_model_prefix"], stored["_draft_model_files"], DRAFT_MODEL_DIR
            )
        if shard_plan is not None:
            args["distributed"] = shard_plan.to_dict()
            args["rank"] = rank

        env = dict(OFFLINE_ENV)
        if params.runtime != "simple-transformers":
            env["XGPU_SERVING_RUNTIME"] = params.runtime
        if shard_plan is not None:
            env["XGPU_NODE_RANK"] = str(rank)
            env["XGPU_SHARD_STRATEGY"] = shard_plan.strategy

        use_distributed_script = shard_plan is not None and params.runtime == "simple-transformers"
        if params.runtime == "llama-cpp":
            chosen_script = self.llama_script
        elif use_distributed_script:
            chosen_script = self.distributed_script
        else:
            chosen_script = self.script
        if use_distributed_script and params.sharding_strategy == ShardingStrategy.TENSOR:
            # PyTorch 2.5 Windows builds lack libuv for c10d TCPStore; disabling libuv works on Linux & Windows.
            env["USE_LIBUV"] = "0"
            command = torchrun_inline_command(
                chosen_script,
                args,
                nproc_per_node=1,
                nnodes=shard_plan.world_size,
                rdzv_endpoint=f"{shard_plan.master_address}:{shard_plan.master_port}",
                rdzv_id=ctx.job.id,
                is_host=(rank == 0),
            )
        else:
            command = python_command(chosen_script, args)

        return Assignment(
            image=image,
            command=command,
            env=env,
            inputs=inputs,
            progress={"pattern": r"XGPU_PROGRESS:([0-9]+(?:\.[0-9]+)?)", "kind": "percent"},
            relay={"requests": REQUESTS_DIR, "responses": RESPONSES_DIR} if rank == 0 else None,
            network=network,
            python=python_runtime(params.python) if params.runtime in ("simple-transformers", "llama-cpp") else None,
        )

    def check_spec(self, params, spec: dict, rng) -> dict | None:
        return None

    def finalize(self, db, storage, job) -> dict | None:
        return None


register(InferenceServer())
