"""WAN distributed training with DiLoCo (Distributed Low-Communication training, Stage 6).

Implements the DiLoCo design from ``docs/research/diloco.md``:
- Pure domain outer-optimizer & Byzantine-resilient aggregation helpers:
  ``clip_delta``, ``aggregate_deltas`` (``mean``, ``trimmed_mean``, ``coordinate_median``),
  and ``outer_nesterov_step`` (SGD with Nesterov momentum over pseudo-gradients).
- ``Diloco`` multi-round workload: schedules ``workers`` independent site tasks per round (each
  running ``H`` inner steps on its shard and uploading ``delta.json`` / ``delta.pt`` +
  ``metrics.json`` to object storage) so nodes behind NAT across WAN sites never need direct
  inter-site connections. Between rounds, ``on_stage_completed`` aggregates worker deltas via
  ``aggregate_deltas`` + ``outer_nesterov_step``, publishes updated global state into
  ``global/state.json`` for the next round's ``XGPU_GLOBAL_DIR``, and enqueues round ``r + 1``.
"""

from __future__ import annotations

import enum
import json
import math
from statistics import median

from pydantic import BaseModel, Field, field_validator

from xgpu.config import get_settings
from xgpu.workloads.ai import OFFLINE_ENV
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
from xgpu.workloads.code_dataset import (
    CODE_DIR,
    DATA_DIR,
    resolve_code_data_datasets,
    validate_code_data_params,
    validate_entrypoint,
)
from xgpu.workloads.inputs import CHECKPOINTS, folder_inputs, resume_inputs
from xgpu.workloads.outputs import METRICS_FILE, stored_metrics
from xgpu.workloads.python_runtime import python_runtime

GLOBAL_DIR = f"{WORK_IN}/global"
GLOBAL_STATE_KEY = "global/state.json"
WORKER_DELTA_FILE = "delta.json"
MAX_DELTA_JSON_BYTES = 16 * 1024 * 1024  # 16 MiB cap for JSON pseudo-gradient vectors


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


# --- Round aggregation helpers -------------------------------------------------------------------


def _read_json_if_present(storage, key: str, max_bytes: int = MAX_DELTA_JSON_BYTES) -> dict | None:
    try:
        raw = storage.read(key, max_bytes)
    except (FileNotFoundError, ValueError):
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _round_worker_prefix(job_prefix: str, round_idx: int, worker_idx: int) -> str:
    return f"{job_prefix}round_{round_idx:04d}/worker_{worker_idx:03d}/"


def _aggregate_round_state(storage, job_prefix: str, params: "DilocoParams", round_idx: int) -> dict | None:
    """Aggregate worker ``delta.json`` vectors (if present) and apply one outer Nesterov step."""
    deltas: list[list[float]] = []
    initial_weights: list[float] | None = None
    for worker_idx in range(params.workers):
        doc = _read_json_if_present(storage, _round_worker_prefix(job_prefix, round_idx, worker_idx) + WORKER_DELTA_FILE)
        if doc is None:
            continue
        vec = doc.get("delta")
        if isinstance(vec, list) and vec and all(isinstance(v, (int, float)) for v in vec):
            deltas.append([float(v) for v in vec])
            if initial_weights is None and isinstance(doc.get("weights"), list) and len(doc["weights"]) == len(vec):
                initial_weights = [float(v) for v in doc["weights"]]
    if not deltas:
        return None

    agg = aggregate_deltas(deltas, method=params.aggregation, max_delta_norm=params.max_delta_norm)
    prev = _read_json_if_present(storage, job_prefix + GLOBAL_STATE_KEY) or {}
    weights = prev.get("weights")
    velocity = prev.get("velocity")
    if not isinstance(weights, list) or len(weights) != len(agg):
        weights = initial_weights if initial_weights is not None else [0.0] * len(agg)
    if not isinstance(velocity, list) or len(velocity) != len(agg):
        velocity = [0.0] * len(agg)

    next_w, next_v = outer_nesterov_step(
        [float(v) for v in weights],
        [float(v) for v in velocity],
        agg,
        outer_lr=params.outer_lr,
        outer_momentum=params.outer_momentum,
    )
    state = {
        "round": round_idx + 1,
        "workers_aggregated": len(deltas),
        "aggregation": params.aggregation.value,
        "weights": next_w,
        "velocity": next_v,
        "pseudo_gradient": agg,
    }
    encoded = json.dumps(state).encode("utf-8")
    storage.put_bytes(job_prefix + GLOBAL_STATE_KEY, encoded)
    storage.put_bytes(f"{job_prefix}global/round_{round_idx + 1:04d}.json", encoded)
    return state


def _aggregate_round_metrics(storage, job_prefix: str, params: "DilocoParams", round_idx: int) -> None:
    """Average numeric worker metrics for ``round_idx`` and write job-level ``metrics.json``."""
    buckets: dict[str, list[float]] = {}
    for worker_idx in range(params.workers):
        metrics = stored_metrics(storage, _round_worker_prefix(job_prefix, round_idx, worker_idx) + METRICS_FILE)
        if not metrics:
            continue
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                buckets.setdefault(key, []).append(float(value))
    summary: dict[str, float | int] = {"rounds_completed": round_idx + 1}
    for key, values in sorted(buckets.items()):
        summary[key] = sum(values) / len(values)
    storage.put_bytes(job_prefix + METRICS_FILE, json.dumps(summary).encode("utf-8"))


# --- Workload contract ---------------------------------------------------------------------------


class DilocoParams(BaseModel):
    code_dataset_id: int = Field(description="Sealed dataset containing the DiLoCo worker training script")
    entrypoint: str = Field(
        default="train_diloco.py",
        min_length=1,
        max_length=200,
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
    python: str | None = Field(
        default=None,
        max_length=16,
        description="Python version on a native node (no Docker); a Docker node uses the inference image",
    )
    extra_args: list[str] = Field(default_factory=list, max_length=64)

    @field_validator("entrypoint")
    @classmethod
    def plain_path(cls, value: str) -> str:
        return validate_entrypoint(value)


def _round_groups(params: DilocoParams, round_idx: int) -> list[GroupSpec]:
    quorum = params.quorum or params.workers
    return [
        GroupSpec(
            tasks=[
                TaskSpec(
                    spec={
                        "round": round_idx,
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
        validate_code_data_params(
            db,
            user,
            code_dataset_id=params.code_dataset_id,
            data_dataset_id=params.data_dataset_id,
            python=params.python,
        )
        return params

    def resolve(self, db, params: DilocoParams, storage) -> dict:
        return resolve_code_data_datasets(
            db,
            storage,
            code_dataset_id=params.code_dataset_id,
            entrypoint=params.entrypoint,
            data_dataset_id=params.data_dataset_id,
        )

    def requirements(self, params: DilocoParams) -> Requirements:
        return Requirements(
            gpu=params.gpu,
            gpu_count=1 if params.gpu else 0,
            min_gpu_memory_mb=params.min_gpu_memory_mb,
        )

    def plan(self, params: DilocoParams, resolved=None) -> list[GroupSpec]:
        return _round_groups(params, 0)

    def on_stage_completed(self, db, storage, job) -> list[GroupSpec]:
        params: DilocoParams = self.parse(job.params)
        work_tasks = [t for t in job.tasks if not t.is_check]
        current_round = max((int(t.spec.get("round", 0)) for t in work_tasks), default=0)
        job_prefix = self.output_prefix(job)
        _aggregate_round_state(storage, job_prefix, params, current_round)
        _aggregate_round_metrics(storage, job_prefix, params, current_round)
        if current_round + 1 < params.rounds:
            return _round_groups(params, current_round + 1)
        return []

    @staticmethod
    def output_prefix(job) -> str:
        return f"{job.user_id}/diloco/{job.id}/"

    def build_assignment(self, ctx: AssignmentContext) -> Assignment:
        params: DilocoParams = self.parse(ctx.job.params)
        stored = ctx.job.params
        spec = ctx.task.spec
        worker_idx = int(spec["worker_index"])
        round_idx = int(spec["round"])
        downloads = folder_inputs(ctx.storage, stored["_code_prefix"], stored["_code_files"], CODE_DIR)
        if stored.get("_data_files"):
            data_files = stored["_data_files"]
            shard_files = [f for i, f in enumerate(data_files) if i % params.workers == worker_idx] or [data_files[0]]
            downloads.extend(folder_inputs(ctx.storage, stored["_data_prefix"], shard_files, DATA_DIR))

        # Download aggregated global state from earlier rounds into XGPU_GLOBAL_DIR.
        job_prefix = self.output_prefix(ctx.job)
        global_prefix = f"{job_prefix}global/"
        global_files = [k[len(global_prefix) :] for k in ctx.storage.list(global_prefix) if k.startswith(global_prefix)]
        if global_files:
            downloads.extend(folder_inputs(ctx.storage, global_prefix, global_files, GLOBAL_DIR))
        downloads.extend(resume_inputs(ctx.storage, job_prefix))

        outputs = upload_outputs(ctx.storage, _round_worker_prefix(job_prefix, round_idx, worker_idx))
        outputs["sync_dirs"] = [CHECKPOINTS]

        return Assignment(
            image=get_settings().inference_image,
            command=["python", f"{CODE_DIR}/{params.entrypoint}", *params.extra_args],
            env={
                **OFFLINE_ENV,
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
            python=python_runtime(params.python),
        )

    def check_spec(self, params, spec: dict, rng) -> dict | None:
        return None

    def finalize(self, db, storage, job) -> dict:
        params: DilocoParams = self.parse(job.params)
        prefix = self.output_prefix(job)
        return {
            "path": prefix,
            "workers": params.workers,
            "rounds": params.rounds,
            "inner_steps": params.inner_steps,
            "aggregation": params.aggregation.value,
            "metrics_file": METRICS_FILE,
            "metrics": stored_metrics(storage, prefix + METRICS_FILE),
        }


register(Diloco())
