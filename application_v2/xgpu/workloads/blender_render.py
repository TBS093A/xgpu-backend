"""Blender render farm workload: a frame range split into independent chunks.

Each chunk is a task group of size 1 running the stock Blender CLI in a container:

    blender -b /work/in/scene.blend --python-expr <settings> -E CYCLES -o /work/out/frame_####
            -F PNG -s <start> -e <end> -a -- --cycles-device OPTIX
"""

from __future__ import annotations

import enum

from pydantic import Field, model_validator

from xgpu.catalog.models import ThreeDModel
from xgpu.catalog.storage_stats import invalidate_storage_cache
from xgpu.verification.images import compare_stored_frames
from xgpu.workloads.base import (
    WORK_IN,
    WORK_OUT,
    Assignment,
    AssignmentContext,
    GroupSpec,
    Requirements,
    TaskSpec,
    check_prefix,
    frame_progress,
    register,
    upload_outputs,
)
from xgpu.workloads.blender import BlenderSceneParams, BlenderWorkload, blender_command, scene_settings
from xgpu.workloads.outputs import register_render, render_prefix, resolve_task_output_key


class OutputFormat(str, enum.Enum):
    PNG = "PNG"
    OPEN_EXR = "OPEN_EXR"
    JPEG = "JPEG"


class BlenderRenderParams(BlenderSceneParams):
    frame_start: int = Field(default=1, ge=0)
    frame_end: int = Field(default=1, ge=0)
    frames_per_task: int = Field(default=10, ge=1, le=10_000)
    output_format: OutputFormat = OutputFormat.PNG
    preview_glb: bool = Field(
        default=False,
        description="When true, export the .blend scene as an interactive browser-viewable preview.glb instead of rendering frames.",
    )

    @model_validator(mode="after")
    def _frames(self):
        if self.frame_end < self.frame_start:
            raise ValueError("frame_end must be >= frame_start")
        if self.frame_end - self.frame_start + 1 > 100_000:
            raise ValueError("at most 100000 frames per job")
        return self


def frame_chunks(start: int, end: int, size: int) -> list[tuple[int, int]]:
    return [(s, min(s + size - 1, end)) for s in range(start, end + 1, size)]


# File extension Blender gives each format; all three (PNG, JPEG, OPEN_EXR) are verified.
FRAME_EXTENSIONS = {OutputFormat.PNG: "png", OutputFormat.JPEG: "jpg", OutputFormat.OPEN_EXR: "exr"}


def frame_file(frame: int, output_format: OutputFormat) -> str:
    """Name Blender writes for ``-o /work/out/frame_####``."""
    return f"frame_{frame:04d}.{FRAME_EXTENSIONS[output_format]}"


class BlenderRender(BlenderWorkload):
    name = "blender-render"
    params_model = BlenderRenderParams
    description = "Render a frame range of a .blend file, split into chunks rendered in parallel."

    def requirements(self, params: BlenderRenderParams) -> Requirements:
        if params.preview_glb:
            return Requirements(gpu=False)
        return super().requirements(params)

    def plan(self, params: BlenderRenderParams, resolved=None) -> list[GroupSpec]:
        if params.preview_glb:
            return [GroupSpec(tasks=[TaskSpec(spec={"frame_start": 1, "frame_end": 1, "preview_glb": True})])]
        return [
            GroupSpec(tasks=[TaskSpec(spec={"frame_start": s, "frame_end": e})])
            for s, e in frame_chunks(params.frame_start, params.frame_end, params.frames_per_task)
        ]

    @staticmethod
    def output_prefix(job) -> str:
        return render_prefix(job)

    def build_command(self, params: BlenderRenderParams, frame_start: int, frame_end: int) -> list[str]:
        if params.preview_glb:
            export_expr = (
                "import os, bpy\n"
                "out_dir = os.path.join(os.environ.get('XGPU_WORK_ROOT') or '/work', 'out')\n"
                "os.makedirs(out_dir, exist_ok=True)\n"
                "bpy.ops.export_scene.gltf(filepath=os.path.join(out_dir, 'preview.glb'), export_format='GLB')\n"
                "print('Fra:1', flush=True)"
            )
            return ["blender", "-b", f"{WORK_IN}/scene.blend", "--python-exit-code", "1", "--python-expr", export_expr]
        settings = scene_settings(params)
        python = "; ".join(["import bpy", "s = bpy.context.scene", *settings]) if settings else None
        args = [
            "-o", f"{WORK_OUT}/frame_####",
            "-F", params.output_format.value,
            "-s", str(frame_start),
            "-e", str(frame_end),
            "-a",
        ]  # fmt: skip
        return blender_command(params, python, args)

    def build_assignment(self, ctx: AssignmentContext) -> Assignment:
        params: BlenderRenderParams = self.parse(ctx.job.params)
        spec = ctx.task.spec
        prefix = check_prefix(ctx.job, ctx.task) if ctx.task.is_check else self.output_prefix(ctx.job)
        return Assignment(
            image=self.image(),
            command=self.build_command(params, spec["frame_start"], spec["frame_end"]),
            inputs=self.scene_input(ctx),
            outputs=upload_outputs(ctx.storage, prefix),
            progress=frame_progress(r"Fra:(\d+)", spec["frame_start"], spec["frame_end"]),
        )

    # --- result verification: one random frame of the chunk, rendered again elsewhere -----------

    def check_spec(self, params: BlenderRenderParams, spec: dict, rng) -> dict | None:
        if params.preview_glb or params.output_format not in FRAME_EXTENSIONS:
            return None
        frame = rng.randint(spec["frame_start"], spec["frame_end"])
        return {"frame_start": frame, "frame_end": frame}

    def compare(self, storage, job, task, check) -> str | None:
        params: BlenderRenderParams = self.parse(job.params)
        name = frame_file(check.spec["frame_start"], params.output_format)
        original_key = resolve_task_output_key(storage, self.output_prefix(job), task, name)
        return compare_stored_frames(storage, original_key, check_prefix(job, check) + name)

    def finalize(self, db, storage, job) -> dict:
        params: BlenderRenderParams = self.parse(job.params)
        if params.preview_glb:
            model = db.get(ThreeDModel, params.model_id)
            work_task = next((t for t in job.tasks if not t.is_check), None)
            src_key = (
                resolve_task_output_key(storage, self.output_prefix(job), work_task, "preview.glb")
                if work_task is not None
                else self.output_prefix(job) + "preview.glb"
            )
            dst_key = f"{model.storage_prefix}preview.glb" if model else self.output_prefix(job) + "preview.glb"
            if src_key != dst_key:
                storage.copy(src_key, dst_key)
            invalidate_storage_cache(storage)
            return {"model_id": params.model_id, "preview_key": dst_key, "preview_extension": "glb"}
        render = register_render(db, job, params.model_id, params.name)
        invalidate_storage_cache(storage)
        return {"render_id": render.id, "path": render.path, "frames": params.frame_end - params.frame_start + 1}

register(BlenderRender())
