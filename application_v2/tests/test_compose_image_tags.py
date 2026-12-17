"""The image tags in docker-compose.yml and .env.example point at current releases."""

from __future__ import annotations

from pathlib import Path


def test_compose_and_env_example_default_tags_are_current() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
    env_example = (repo_root / "compose.env.example").read_text(encoding="utf-8")
    assert "0.10.0" not in compose and "0.6.0" not in compose
    assert "0.10.0" not in env_example and "0.6.0" not in env_example
    assert "XGPU_BACKEND_TAG:-0.59.0" in compose
    assert "XGPU_FRONTEND_TAG:-0.23.2" in compose
    assert "XGPU_BACKEND_TAG=0.59.0" in env_example
    assert "XGPU_FRONTEND_TAG=0.23.2" in env_example
