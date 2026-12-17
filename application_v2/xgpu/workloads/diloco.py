"""WAN distributed training with DiLoCo (Distributed Low-Communication training, Stage 6).

Implements the DiLoCo design from ``docs/research/diloco.md``:
- Pure domain outer-optimizer & Byzantine-resilient aggregation helpers:
  ``clip_delta``, ``aggregate_deltas`` (``mean``, ``trimmed_mean``, ``coordinate_median``),
  and ``outer_nesterov_step`` (SGD with Nesterov momentum over pseudo-gradients).
- ``Diloco`` workload: schedules ``workers`` independent site tasks per round (each running ``H``
  inner AdamW steps on its shard and uploading ``delta.pt`` + ``metrics.json`` to object storage)
  so nodes behind NAT across WAN sites never need direct inter-site connections.
"""

from __future__ import annotations

import enum
import math
from statistics import median

from pydantic import BaseModel, Field

from xgpu.catalog.models import Dataset
from xgpu.config import get_settings
from xgpu.workloads.base import (
    WORK_IN,
    WORK_OUT,
    Assignment,
    AssignmentContext,
    GroupSpec,
    Requirements,
    TaskSpec,
    Workload,
    WorkloadError,
    permille_progress,
    register,
    upload_outputs,
)
from xgpu.workloads.inputs import (
    CHECKPOINTS,
    dataset_files,
    dataset_inputs,
    readable_dataset,
    resume_inputs,
)
from xgpu.workloads.outputs import METRICS_FILE, stored_metrics

CODE_DIR = f"{WORK_IN}/code"
DATA_DIR = f"{WORK_IN}/data"
GLOBAL_DIR = f"{WORK_IN}/global"


class AggregationMethod(str, enum.Enum):
    MEAN = "mean"
    TRIMMED_MEAN = "trimmed_mean"
    COORDINATE_MEDIAN = "coordinate_median"


# --- Pure domain DiLoCo outer-step math (unit-tested without PyTorch) ----------------------------


def clip_delta(delta: list[float], max_norm: float | None) -> list[float]:
    """L2-clip a pseudo-gradient vector to ``max_norm`` to bound untrusted worker outliers."""
    if max_norm is None or max_norm <= 0:
        return list(delta)
    norm = math.sqrt(sum(v * v for v in delta))
    if norm <= max_norm or norm == 0.0:
        return list(delta)
    scale = max_norm / norm
    return [v * scale for v in delta]


def aggregate_deltas(
    deltas: list[list[float]],
    *,
    method: AggregationMethod = AggregationMethod.MEAN,
    max_delta_norm: float | None = None,
    trim_fraction: float = 0.2,
) -> list[float]:
    """Aggregate worker pseudo-gradients with optional norm clipping and robust estimators."""
    if not deltas:
        raise ValueError("At least one worker delta is required for aggregation")
    dim = len(deltas[0])
    if any(len(d) != dim for d in deltas):
        raise ValueError("All worker deltas must have the same dimension")
    clipped = [clip_delta(d, max_delta_norm) for d in deltas]

    if method == AggregationMethod.COORDINATE_MEDIAN:
        return [float(median(d[i] for d in clipped)) for i in range(dim)]

    if method == AggregationMethod.TRIMMED_MEAN:
        k = int(len(clipped) * trim_fraction)
        if k > 0 and len(clipped) - 2 * k >= 1:
            result = []
            for i in range(dim):
                col = sorted(d[i] for d in clipped)[k : len(clipped) - k]
                result.append(sum(col) / len(col))
            return result

    return [sum(d[i] for d in clipped) / len(clipped) for i in range(dim)]


def outer_nesterov_step(
    weights: list[float],
    velocity: list[float],
    pseudo_gradient: list[float],
    *,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
) -> tuple[list[float], list[float]]:
    """Apply one DiLoCo outer Nesterov SGD step: ``theta_{r+1} = theta_r - lr * (mu * v_{r+1} + delta)``."""
    if not (len(weights) == len(velocity) == len(pseudo_gradient)):
        raise ValueError("weights, velocity, and pseudo_gradient must have equal length")
    next_v = [outer_momentum * v + g for v, g in zip(velocity, pseudo_gradient)]
    next_w = [w - outer_lr * (outer_momentum * nv + g) for w, nv, g in zip(weights, next_v, pseudo_gradient)]
    return next_w, next_v


# --- Workload contract ---------------------------------------------------------------------------


class DilocoParams(BaseModel):
    code_dataset_id: int = Field(description="Sealed dataset containing the DiLoCo worker training script")
    entrypoint: str = Field(
        default="train_diloco.py",
        min_length=1,
        max_length=200,
        pattern=r"^[A-Za-z0-9_./-]+$",
        description="Python script inside the code dataset",
    )
    data_dataset_id: int | None = Field(default=None, description="Optional sealed dataset sharded by worker index")
    workers: int = Field(default=2, ge=2, le=64, description="Number of independent WAN worker sites per round")
    inner_steps: int = Field(default=100, ge=1, le=50_000, description="Inner AdamW steps (H) per round")
    rounds: int = Field(default=4, ge=1, le=1_000, description="Outer synchronization rounds")
    outer_lr: float = Field(default=0.7, gt=0.0, le=10.0)
    outer_momentum: float = Field(default=0.9, ge=0.0, lt=1.0)
    aggregation: AggregationMethod = Field(
        default=AggregationMethod.TRIMMED_MEAN,
        description="Outer pseudo-gradient aggregation (mean, trimmed_mean, coordinate_median)",
    )
    max_delta_norm: float | None = Field(
        default=10.0, gt=0.0, description="Optional L2 norm clip per worker delta (defends against poisoned updates)"
    )
    quorum: int | None = Field(
        default=None, ge=1, le=64, description="Minimum workers needed to close a round (defaults to workers)"
    )
    gpu: bool = True
    min_gpu_memory_mb: int = Field(default=0, ge=0)
    extra_args: list[str] = Field(default_factory=list, max_length=64)


class Diloco(Workload):
    name = "diloco"
    params_model = DilocoParams
    checkpoint_grace_seconds = 90
    description = (
        "WAN distributed training using DiLoCo: independent worker sites train for H inner steps "
        "and exchange pseudo-gradients through object storage with robust outer Nesterov averaging."
    )

    def validate(self, db, user, raw_params):
        params: DilocoParams = super().validate(db, user, raw_params)
        if params.quorum is not None and params.quorum > params.workers:
            raise WorkloadError("quorum cannot exceed workers")
        if ".." in params.entrypoint.split("/"):
            raise WorkloadError("entrypoint must stay inside the code dataset")
        readable_dataset(db, user, params.code_dataset_id)
        if params.data_dataset_id is not None:
            readable_dataset(db, user, params.data_dataset_id)
        return params

    def resolve(self, db, params: DilocoParams, storage) -> dict:
        code_ds = db.get(Dataset, params.code_dataset_id)
        code_keys = dataset_files(storage, code_ds)
        expected_suffix = f"/{params.entrypoint.lstrip('/')}"
        if not any(k.endswith(expected_suffix) or k == code_ds.storage_prefix + params.entrypoint for k in code_keys):
            raise WorkloadError(f"entrypoint '{params.entrypoint}' not found in code dataset")
        resolved: dict = {"_code_prefix": code_ds.storage_prefix, "_code_keys": code_keys}
        if params.data_dataset_id is not None:
            data_ds = db.get(Dataset, params.data_dataset_id)
            resolved["_data_prefix"] = data_ds.storage_prefix
            resolved["_data_keys"] = dataset_files(storage, data_ds)
        return resolved

    def requirements(self, params: DilocoParams) -> Requirements:
        return Requirements(
            gpu=params.gpu,
            gpu_count=1 if params.gpu else 0,
            min_gpu_memory_mb=params.min_gpu_memory_mb,
        )

    def plan(self, params: DilocoParams, resolved=None) -> list[GroupSpec]:
        quorum = params.quorum or params.workers
        return [
            GroupSpec(
                tasks=[
                    TaskSpec(
                        spec={
                            "round": 0,
                            "worker_index": worker_idx,
                            "workers": params.workers,
                            "quorum": quorum,
                            "aggregation": params.aggregation.value,
                        }
                    )
                ]
            )
            for worker_idx in range(params.workers)
        ]

    @staticmethod
    def output_prefix(job) -> str:
        return f"{job.user_id}/diloco/{job.id}/"

    def build_assignment(self, ctx: AssignmentContext) -> Assignment:
        params: DilocoParams = self.parse(ctx.job.params)
        stored = ctx.job.params
        spec = ctx.task.spec
        worker_idx = int(spec["worker_index"])
        round_idx = int(spec["round"])
        downloads = dataset_inputs(ctx.storage, stored["_code_keys"], range(len(stored["_code_keys"])), CODE_DIR)
        if stored.get("_data_keys"):
            # Deterministic shard per worker index across the dataset
            shard_indices = [i for i in range(len(stored["_data_keys"])) if i % params.workers == worker_idx]
            if not shard_indices:
                shard_indices = [0]
            downloads.extend(dataset_inputs(ctx.storage, stored["_data_keys"], shard_indices, DATA_DIR))
        downloads.extend(resume_inputs(ctx.storage, self.output_prefix(ctx.job)))

        outputs = upload_outputs(ctx.storage, f"{self.output_prefix(ctx.job)}round_{round_idx:04d}/worker_{worker_idx:03d}/")
        outputs["sync_dirs"] = [CHECKPOINTS]

        return Assignment(
            image=get_settings().inference_image,
            command=["python", f"{CODE_DIR}/{params.entrypoint.lstrip('/')}", *params.extra_args],
            env={
                "XGPU_DILOCO_ROUND": str(round_idx),
                "XGPU_DILOCO_ROUNDS": str(params.rounds),
                "XGPU_DILOCO_WORKER_INDEX": str(worker_idx),
                "XGPU_DILOCO_WORKERS": str(params.workers),
                "XGPU_DILOCO_INNER_STEPS": str(params.inner_steps),
                "XGPU_DILOCO_OUTER_LR": str(params.outer_lr),
                "XGPU_DILOCO_OUTER_MOMENTUM": str(params.outer_momentum),
                "XGPU_DILOCO_AGGREGATION": params.aggregation.value,
                "XGPU_CODE_DIR": CODE_DIR,
                "XGPU_DATA_DIR": DATA_DIR,
                "XGPU_GLOBAL_DIR": GLOBAL_DIR,
                "XGPU_OUT_DIR": WORK_OUT,
            },
            inputs=downloads,
            outputs=outputs,
            progress=permille_progress(),
        )

    def check_spec(self, params, spec: dict, rng) -> dict | None:
        return None

    def finalize(self, db, storage, job) -> dict:
        params: DilocoParams = self.parse(job.params)
        return {
            "path": self.output_prefix(job),
            "workers": params.workers,
            "rounds": params.rounds,
            "inner_steps": params.inner_steps,
            "aggregation": params.aggregation.value,
            "metrics_file": METRICS_FILE,
            "metrics": stored_metrics(storage, self.output_prefix(job)),
        }


register(Diloco())
