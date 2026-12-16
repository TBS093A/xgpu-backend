"""Versioned training recipes and rejection of unsupported combinations."""

from __future__ import annotations

import pytest
from xgpu.workloads.recipes import EnvironmentSpec, get_recipe


def test_versioned_recipes_and_unsupported_combo_rejection() -> None:
    fsdp = get_recipe("fsdp-full-finetune", "1.0.0")
    valid_env = EnvironmentSpec("pytorch", "2.4", "12.4", "3.11")
    job_spec = fsdp.build_job_spec(env=valid_env, gpu_count=4, vram_mb_per_gpu=40960)
    assert job_spec["params"]["recipe_ref"] == "fsdp-full-finetune@1.0.0"
    assert job_spec["params"]["checkpoint_resume_enabled"] is True

    # Unsupported CUDA 11.8 rejected cleanly
    bad_env = EnvironmentSpec("pytorch", "2.4", "11.8", "3.11")
    with pytest.raises(ValueError, match="Unsupported environment"):
        fsdp.build_job_spec(env=bad_env, gpu_count=4, vram_mb_per_gpu=40960)
    # Insufficient GPUs rejected cleanly
    with pytest.raises(ValueError, match="requires at least 2 GPUs"):
        fsdp.build_job_spec(env=valid_env, gpu_count=1, vram_mb_per_gpu=40960)
