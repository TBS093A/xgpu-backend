"""The image tags in docker-compose.yml and .env.example point at current releases."""

from __future__ import annotations

from pathlib import Path


def test_compose_and_env_example_default_tags_are_current() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
    env_example = (repo_root / "compose.env.example").read_text(encoding="utf-8")
    assert "0.10.0" not in compose and "0.6.0" not in compose
    assert "0.10.0" not in env_example and "0.6.0" not in env_example
    assert "XGPU_BACKEND_TAG:-0.97.2" in compose
    assert "XGPU_FRONTEND_TAG:-0.53.1" in compose
    assert "XGPU_PLUGIN_INFRA_TAG:-0.14.1" in compose
    assert "XGPU_PLUGIN_HARNESS_TAG:-0.8.1" in compose
    assert "XGPU_PLUGIN_ARTEX_TAG:-0.9.1" in compose
    assert "XGPU_BACKEND_TAG=0.97.2" in env_example
    assert "XGPU_FRONTEND_TAG=0.53.1" in env_example
    for image in (
        "ghcr.io/tbs093a/xgpu-blender:4.2.23",
        "ghcr.io/tbs093a/xgpu-gltf-preview:0.1.0",
        "ghcr.io/tbs093a/xgpu-ffmpeg:6.1",
        "ghcr.io/tbs093a/xgpu-inference:4",
    ):
        assert image in compose
        assert image in env_example
    assert ":latest" not in compose
