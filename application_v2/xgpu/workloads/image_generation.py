"""Text-to-image generation: a diffusers pipeline of the AI catalog (Stable Diffusion, SDXL,
Flux, ...) renders images from prompts; the images become a dataset.

Image indices 0..images-1 are split into chunks; each chunk is a task running
``inference_scripts/generate.py`` in ``XGPU_INFERENCE_IMAGE`` (see ``workloads/ai.py``). Image
``index`` uses prompt ``index % len(prompts)`` and a seed drawn from (seed, index), with its
noise from a CPU generator: the same job gives the same images, and any image can be generated
again on another node (result verification compares one image per chunk, with a wider tolerance
than renders: diffusion in half precision drifts a little between GPU models).

Output under ``<user>/datasets/<job>/``: ``images/img_<index>.png`` and one
``metadata/<start>_<end>.jsonl`` per chunk (index, file, prompt, seed).
"""

from __future__ import annotations

import enum
import random
from pathlib import Path

from pydantic import Field, field_validator

from xgpu.authz.policy import AI_MODELS, can_read
from xgpu.catalog.models import AiModel, Dataset
from xgpu.verification.images import compare_stored_frames
from xgpu.workloads.ai import AiModelParams, AiModelWorkload
from xgpu.workloads.base import WORK_IN, WORK_OUT, GroupSpec, TaskSpec, WorkloadError, check_prefix, register
from xgpu.workloads.inputs import dataset_files, dataset_inputs, folder_files, folder_inputs, local_path, readable_dataset
from xgpu.workloads.outputs import index_chunks, register_dataset

# The prompts travel in the command line (one argument is at most 128 KiB on Linux).
MAX_PROMPTS_BYTES = 32 * 1024
# Mean absolute difference allowed between two generations of the same image (0..1).
TOLERANCE = 0.06
INPUT_IMAGES_DIR = f"{WORK_IN}/inputs"
CONTROLNET_DIR = f"{WORK_IN}/controlnet"
IMAGE_EXTENSIONS = frozenset({"png", "jpg", "jpeg", "webp", "bmp"})


class GenerationMode(str, enum.Enum):
    TXT2IMG = "txt2img"
    IMG2IMG = "img2img"
    CONTROLNET = "controlnet"


class ImageGenerationParams(AiModelParams):
    mode: GenerationMode = Field(default=GenerationMode.TXT2IMG, description="txt2img, img2img, or controlnet")
    prompts: list[str] = Field(
        min_length=1, max_length=100, description="Image n uses prompt n % len(prompts)"
    )
    negative_prompt: str | None = Field(default=None, max_length=2_000)
    images: int = Field(default=10, ge=1, le=100_000)
    images_per_task: int = Field(default=10, ge=1, le=500)
    seed: int = Field(default=0, ge=0, le=2**31 - 1, description="Same seed, model and prompts: the same images")
    width: int = Field(default=512, ge=64, le=2_048, multiple_of=8)
    height: int = Field(default=512, ge=64, le=2_048, multiple_of=8)
    steps: int = Field(default=30, ge=1, le=200)
    guidance_scale: float = Field(default=7.0, ge=0, le=30)
    input_dataset_id: int | None = Field(
        default=None, description="Sealed image dataset required for img2img and controlnet modes"
    )
    strength: float = Field(default=0.75, gt=0.0, le=1.0, description="img2img denoising strength (0..1)")
    controlnet_model_id: int | None = Field(
        default=None, description="AI catalog ControlNet model ID required when mode=controlnet"
    )
    controlnet_conditioning_scale: float = Field(
        default=1.0, ge=0.0, le=2.0, description="controlnet conditioning scale"
    )

    @field_validator("prompts")
    @classmethod
    def _prompts(cls, prompts: list[str]) -> list[str]:
        prompts = [prompt.strip() for prompt in prompts]
        if not all(prompts):
            raise ValueError("prompts must not be empty")
        if sum(len(prompt.encode()) for prompt in prompts) > MAX_PROMPTS_BYTES:
            raise ValueError(f"prompts take at most {MAX_PROMPTS_BYTES // 1024} KiB together")
        return prompts


def image_seed(seed: int, index: int) -> int:
    """Seed of image ``index``: drawn from (seed, index) only."""
    return random.Random(f"xgpu:generation:{seed}:{index}").randrange(2**31)


def image_file(index: int) -> str:
    return f"images/img_{index:06d}.png"


class ImageGeneration(AiModelWorkload):
    name = "image-generation"
    params_model = ImageGenerationParams
    description = (
        "Generate images from text prompts, input images (img2img), or ControlNet conditioning "
        "with a diffusers model of the AI catalog (Stable Diffusion, SDXL, Flux)."
    )
    script = (Path(__file__).parent / "inference_scripts" / "generate.py").read_text()

    def validate(self, db, user, raw_params):
        params: ImageGenerationParams = super().validate(db, user, raw_params)
        if params.mode in (GenerationMode.IMG2IMG, GenerationMode.CONTROLNET):
            if params.input_dataset_id is None:
                raise WorkloadError(f"mode {params.mode.value} requires input_dataset_id")
            readable_dataset(db, user, params.input_dataset_id)
        if params.mode == GenerationMode.CONTROLNET:
            if params.controlnet_model_id is None:
                raise WorkloadError("mode controlnet requires controlnet_model_id")
            cn_model = db.get(AiModel, params.controlnet_model_id)
            if cn_model is None:
                raise WorkloadError("ControlNet AI model not found", status_code=404)
            if not can_read(db, user, cn_model, AI_MODELS):
                raise WorkloadError("Not enough permissions for this ControlNet model", status_code=403)
        return params

    def resolve(self, db, params: ImageGenerationParams, storage) -> dict:
        resolved = super().resolve(db, params, storage)
        if params.input_dataset_id is not None:
            dataset = db.get(Dataset, params.input_dataset_id)
            resolved["_input_images"] = dataset_files(storage, dataset, IMAGE_EXTENSIONS)
        if params.controlnet_model_id is not None:
            cn_model = db.get(AiModel, params.controlnet_model_id)
            resolved["_controlnet_prefix"] = cn_model.storage_prefix
            resolved["_controlnet_files"] = folder_files(storage, cn_model.storage_prefix, "ControlNet model")
        return resolved

    def plan(self, params: ImageGenerationParams, resolved=None) -> list[GroupSpec]:
        total = len(resolved["_input_images"]) if resolved and resolved.get("_input_images") else params.images
        return [
            GroupSpec(tasks=[TaskSpec(spec={"start": s, "end": e})])
            for s, e in index_chunks(total, params.images_per_task)
        ]

    def script_args(self, params: ImageGenerationParams, stored: dict, start: int, end: int) -> dict:
        input_keys = stored.get("_input_images") or []
        items = []
        for index in range(start, end + 1):
            entry = {"index": index, "prompt": index % len(params.prompts), "seed": image_seed(params.seed, index)}
            if input_keys:
                entry["input_image"] = local_path(INPUT_IMAGES_DIR, input_keys, index % len(input_keys))
            items.append(entry)
        return {
            "mode": params.mode.value,
            "prompts": params.prompts,
            "negative_prompt": params.negative_prompt,
            "width": params.width,
            "height": params.height,
            "steps": params.steps,
            "guidance_scale": params.guidance_scale,
            "strength": params.strength,
            "controlnet_dir": CONTROLNET_DIR if stored.get("_controlnet_files") else None,
            "controlnet_conditioning_scale": params.controlnet_conditioning_scale,
            "items": items,
            "out": WORK_OUT,
        }

    def item_inputs(self, ctx, start: int, end: int) -> list[dict[str, str]]:
        stored = ctx.job.params
        downloads: list[dict[str, str]] = []
        if stored.get("_controlnet_files"):
            downloads.extend(
                folder_inputs(ctx.storage, stored["_controlnet_prefix"], stored["_controlnet_files"], CONTROLNET_DIR)
            )
        if stored.get("_input_images"):
            keys = stored["_input_images"]
            indices = sorted({idx % len(keys) for idx in range(start, end + 1)})
            downloads.extend(dataset_inputs(ctx.storage, keys, indices, INPUT_IMAGES_DIR))
        return downloads

    # --- result verification: one random image of the chunk, generated again elsewhere --------

    def compare(self, storage, job, task, check) -> str | None:
        from xgpu.workloads.outputs import resolve_task_output_key

        name = image_file(check.spec["start"])
        original_key = resolve_task_output_key(storage, self.output_prefix(job), task, name)
        return compare_stored_frames(storage, original_key, check_prefix(job, check) + name, tolerance=TOLERANCE)

    def finalize(self, db, storage, job) -> dict:
        params: ImageGenerationParams = self.parse(job.params)
        input_keys = job.params.get("_input_images") or []
        total = len(input_keys) if input_keys else params.images
        chunks = len(index_chunks(total, params.images_per_task))
        dataset = register_dataset(
            db,
            job,
            name=params.name or f"generated {job.id[:8]}",
            description=f"image-generation ({params.mode.value}), AI model {params.ai_model_id}, seed {params.seed}, "
            f"{total} images of {len(params.prompts)} prompt(s)",
            file_count=total + chunks,
        )
        return {
            "path": self.output_prefix(job),
            "dataset_id": dataset.id,
            "mode": params.mode.value,
            "images": total,
            "metadata_files": chunks,
            "seed": params.seed,
        }


register(ImageGeneration())
