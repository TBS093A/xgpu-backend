"""Blender workloads pick the render engine and order the CLI arguments Blender expects."""

from __future__ import annotations

from xgpu.workloads.blender import RenderEngine
from xgpu.workloads.blender_render import BlenderRender, BlenderRenderParams
from xgpu.workloads.blender_synthetic import BlenderSynthetic, BlenderSyntheticParams


def test_blender_engine_selection_and_cli_argument_ordering() -> None:
    # Render: -E CYCLES precedes --python-expr and -a
    r_cmd = BlenderRender().build_command(
        BlenderRenderParams(model_id=1, engine=RenderEngine.CYCLES, resolution_x=640, samples=16, device="CUDA"),
        1,
        2,
    )
    assert r_cmd.index("-E") < r_cmd.index("--python-expr") < r_cmd.index("-a")
    assert r_cmd[r_cmd.index("-E") + 1] == "CYCLES"
    assert r_cmd[-2:] == ["--cycles-device", "CUDA"]

    # Synthetic: -E CYCLES precedes --python-expr (where bpy.ops.render.render() runs!)
    s_cmd = BlenderSynthetic().build_command(
        BlenderSyntheticParams(model_id=1, engine=RenderEngine.CYCLES, device="CPU"),
        0,
        2,
        {},
    )
    assert s_cmd.index("-E") < s_cmd.index("--python-expr")
    assert s_cmd[s_cmd.index("-E") + 1] == "CYCLES"

    # EEVEE in Blender 4.2+ emits BLENDER_EEVEE_NEXT
    e_cmd = BlenderRender().build_command(
        BlenderRenderParams(model_id=1, engine="BLENDER_EEVEE"),
        1,
        1,
    )
    assert e_cmd[e_cmd.index("-E") + 1] == "BLENDER_EEVEE_NEXT"
    assert "--cycles-device" not in e_cmd

    # AUTO device injects universal Cycles GPU fallback probe and omits hard --cycles-device flag
    auto_cmd = BlenderRender().build_command(
        BlenderRenderParams(model_id=1, engine=RenderEngine.CYCLES, device="AUTO", samples=32),
        1,
        1,
    )
    assert "--cycles-device" not in auto_cmd
    expr = auto_cmd[auto_cmd.index("--python-expr") + 1]
    compile(expr, "<blender-auto>", "exec")
    assert "'OPTIX', 'CUDA', 'HIP'" in expr
    assert "s.cycles.samples = 32" in expr
    assert BlenderRender().requirements(BlenderRenderParams(model_id=1, device="AUTO")).gpu is True
