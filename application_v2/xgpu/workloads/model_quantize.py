"""GGUF model quantization workload (``model-quantize``) powered by native ``llama-quantize``.

Converts/re-quantizes an AI model into a fast GGUF artifact (e.g. ``Q4_K_M``, ``Q5_K_M``,
``IQ4_XS``, ``Q8_0``), publishes it as a new catalog ``AiModel``, and optionally registers it
as an immutable ``ModelVersion`` in Model Registry for 1-click ``llama-cpp`` serving.
"""

from __future__ import annotations

import enum
import json
import math
from pathlib import Path

from pydantic import Field
from sqlalchemy import func

from xgpu.authz.policy import AI_MODELS, can_read
from xgpu.catalog.models import AiModel
from xgpu.experiments.models import ModelFamily, ModelStage, ModelVersion
from xgpu.workloads.ai import AiDevice, AiModelParams, AiModelWorkload
from xgpu.workloads.base import (
    WORK_IN,
    WORK_OUT,
    AssignmentContext,
    GroupSpec,
    Requirements,
    TaskSpec,
    WorkloadError,
    register,
)
from xgpu.workloads.inputs import CHECKPOINTS, folder_files, folder_inputs
from xgpu.workloads.outputs import MAX_METRICS_BYTES, resolve_job_metrics_key

BASE_MODEL_DIR = f"{WORK_IN}/base_model"


class GgufQuantType(str, enum.Enum):
    Q4_K_M = "Q4_K_M"
    Q4_K_S = "Q4_K_S"
    Q5_K_M = "Q5_K_M"
    Q5_K_S = "Q5_K_S"
    Q6_K = "Q6_K"
    Q8_0 = "Q8_0"
    IQ4_XS = "IQ4_XS"
    Q3_K_M = "Q3_K_M"
    Q3_K_L = "Q3_K_L"
    Q2_K = "Q2_K"


class ModelQuantizeParams(AiModelParams):
    device: AiDevice = AiDevice.CPU
    quant_type: GgufQuantType = Field(
        default=GgufQuantType.Q4_K_M,
        description="Target llama.cpp GGUF quantization format (Q4_K_M is the best speed/quality balance).",
    )
    gguf_file: str | None = Field(
        default=None,
        max_length=256,
        description="Optional specific .gguf filename in the source AI model folder.",
    )
    base_ai_model_id: int | None = Field(
        default=None,
        description="Optional base AI model ID when the source AI model is a LoRA adapter to merge first.",
    )
    register_family_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional ModelFamily ID to automatically register the quantized GGUF version into.",
    )
    register_family_name: str | None = Field(
        default=None,
        max_length=128,
        description="Optional ModelFamily name to create or reuse in the job's project for auto-registration.",
    )


def _read_quantize_metrics(storage, prefix: str, job) -> dict:
    """Read metrics.json from the winning attempt, preserving both numbers and digest/file metadata."""
    key = resolve_job_metrics_key(storage, prefix, job)
    try:
        raw = json.loads(storage.read(key, MAX_METRICS_BYTES))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict = {}
    for name, value in raw.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float) and math.isfinite(value):
            out[str(name)] = value
        elif isinstance(value, str) and len(value) <= 256:
            out[str(name)] = value
    return out


def _auto_register_version(db, job, model: AiModel, params: ModelQuantizeParams, metrics: dict) -> dict | None:
    fam: ModelFamily | None = None
    if params.register_family_id:
        fam = db.get(ModelFamily, params.register_family_id)
    elif params.register_family_name and job.project_id is not None:
        fam_name = params.register_family_name.strip()
        fam = (
            db.query(ModelFamily)
            .filter(ModelFamily.project_id == job.project_id, ModelFamily.name == fam_name)
            .first()
        )
        if fam is None:
            fam = ModelFamily(
                project_id=job.project_id,
                user_id=job.user_id,
                name=fam_name,
                framework="llama-cpp",
                model_card=f"## {fam_name}\n\nAuto-quantized to `{params.quant_type.value}` GGUF via `model-quantize`.",
            )
            db.add(fam)
            db.flush()
    if fam is None:
        return None
    prev = db.query(func.max(ModelVersion.version)).filter(ModelVersion.family_id == fam.id).scalar() or 0
    digest = str(metrics.get("artifact_digest") or f"sha256:{job.id.replace('-', '').ljust(64, '0')[:64]}")
    mv = ModelVersion(
        family_id=fam.id,
        version=prev + 1,
        artifact_uri=f"ai-model://{model.id}",
        artifact_digest=digest,
        io_signature={
            "format": "gguf",
            "quant_type": params.quant_type.value,
            "output_file": metrics.get("output_file"),
        },
        stage=ModelStage.STAGING,
        aliases=[params.quant_type.value.lower()],
        promotion_history=[],
    )
    db.add(mv)
    db.flush()
    return {"family_id": fam.id, "family_name": fam.name, "version_id": mv.id, "version": mv.version}


class ModelQuantize(AiModelWorkload):
    name = "model-quantize"
    params_model = ModelQuantizeParams
    chains_from = {"lora-finetune": {"ai_model_id": "ai_model_id"}}
    description = (
        "Quantize an AI model into a high-speed GGUF artifact (Q4_K_M, Q5_K_M, Q8_0, IQ4_XS) using "
        "llama-quantize, publish a new AI model, and optionally auto-register it in Model Registry."
    )
    script = (Path(__file__).parent / "inference_scripts" / "quantize_gguf.py").read_text()

    def validate(self, db, user, raw_params):
        params: ModelQuantizeParams = super().validate(db, user, raw_params)
        if params.base_ai_model_id is not None:
            base = db.get(AiModel, params.base_ai_model_id)
            if base is None:
                raise WorkloadError("Base AI model not found", status_code=404)
            if not can_read(db, user, base, AI_MODELS):
                raise WorkloadError("Not enough permissions for the base AI model", status_code=403)
        if params.register_family_id is not None:
            fam = db.get(ModelFamily, params.register_family_id)
            if fam is None:
                raise WorkloadError("Target ModelFamily not found", status_code=404)
        return params

    def resolve(self, db, params: ModelQuantizeParams, storage) -> dict:
        resolved = super().resolve(db, params, storage)
        if params.base_ai_model_id is not None:
            base = db.get(AiModel, params.base_ai_model_id)
            resolved["_base_model_prefix"] = base.storage_prefix
            resolved["_base_model_files"] = folder_files(
                storage, base.storage_prefix, "Base AI model", exclude_prefixes=(f"{CHECKPOINTS}/",)
            )
        return resolved

    def requirements(self, params: ModelQuantizeParams) -> Requirements:
        return Requirements(gpu=params.device == AiDevice.CUDA, min_gpu_memory_mb=params.min_gpu_memory_mb)

    def plan(self, params: ModelQuantizeParams, resolved=None) -> list[GroupSpec]:
        return [GroupSpec(tasks=[TaskSpec(spec={"start": 0, "end": 0})])]

    @staticmethod
    def output_prefix(job) -> str:
        return f"{job.user_id}/ai_models/jobs/{job.id}/"

    def script_args(self, params: ModelQuantizeParams, stored: dict, start: int, end: int) -> dict:
        out: dict = {
            "out": WORK_OUT,
            "quant_type": params.quant_type.value,
            "gguf_file": params.gguf_file,
        }
        if stored.get("_base_model_prefix"):
            out["base_model"] = BASE_MODEL_DIR
        return out

    def item_inputs(self, ctx: AssignmentContext, start: int, end: int) -> list[dict[str, str]]:
        stored = ctx.job.params
        if stored.get("_base_model_prefix"):
            return folder_inputs(ctx.storage, stored["_base_model_prefix"], stored["_base_model_files"], BASE_MODEL_DIR)
        return []

    def progress(self, start: int, end: int) -> dict:
        return {"pattern": r"XGPU_PROGRESS:([0-9]+(?:\.[0-9]+)?)", "kind": "percent"}

    def check_spec(self, params, spec: dict, rng) -> dict | None:
        return None

    def finalize(self, db, storage, job) -> dict:
        from xgpu.catalog.taxonomy import resolve_model_taxonomy

        params: ModelQuantizeParams = self.parse(job.params)
        prefix = self.output_prefix(job)
        src = db.get(AiModel, params.ai_model_id)
        default_name = f"{src.name} ({params.quant_type.value})" if src else f"gguf-{params.quant_type.value}-{job.id[:8]}"
        final_name = (params.name or default_name)[:200]
        arch, task_name = resolve_model_taxonomy(
            name=final_name,
            architecture=getattr(src, "architecture", None) if src else None,
            task=getattr(src, "task", None) if src else None,
        )
        model = AiModel(
            user_id=job.user_id,
            project_id=job.project_id,
            name=final_name,
            path=prefix,
            architecture=arch,
            task=task_name,
            tags=["gguf", params.quant_type.value.lower()],
        )
        db.add(model)
        db.flush()
        metrics = _read_quantize_metrics(storage, prefix, job)
        registered = _auto_register_version(db, job, model, params, metrics)
        return {
            "path": prefix,
            "ai_model_id": model.id,
            "source_ai_model_id": params.ai_model_id,
            "quant_type": params.quant_type.value,
            "metrics": metrics,
            "registered_model": registered,
        }


register(ModelQuantize())
