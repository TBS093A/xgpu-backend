"""Local configuration storage for the XGPU CLI & SDK (~/.config/xgpu/config.json)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CONFIG_PATH = Path.home() / ".config" / "xgpu" / "config.json"


@dataclass(frozen=True)
class XgpuConfig:
    """Resolved connection configuration (URL + Bearer PAT/JWT)."""

    base_url: str
    token: str


def _resolve_config_path(path: Path | str | None = None) -> Path:
    if path is not None:
        return Path(path)
    env_path = os.environ.get("XGPU_CONFIG")
    return Path(env_path) if env_path else DEFAULT_CONFIG_PATH


def normalize_api_base(url: str) -> str:
    """Normalize a user-supplied base URL to the XGPU API root (ending without trailing slash)."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("XGPU base URL cannot be empty")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    return cleaned


def save_config(base_url: str, token: str, path: Path | str | None = None) -> Path:
    """Persist URL & token to disk with owner-only permissions (0600)."""
    target = _resolve_config_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"base_url": normalize_api_base(base_url), "token": token.strip()}
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(target)
    return target


def load_config(
    *,
    base_url: str | None = None,
    token: str | None = None,
    path: Path | str | None = None,
) -> XgpuConfig:
    """Load credentials with precedence: explicit args > env vars > config file."""
    file_data: dict[str, str] = {}
    cfg_path = _resolve_config_path(path)
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                file_data = {str(k): str(v) for k, v in loaded.items() if isinstance(v, str)}
        except (OSError, json.JSONDecodeError):
            file_data = {}

    resolved_url = base_url or os.environ.get("XGPU_URL") or file_data.get("base_url") or ""
    resolved_token = token or os.environ.get("XGPU_TOKEN") or file_data.get("token") or ""
    if not resolved_url:
        raise ValueError("Missing XGPU URL. Pass --url, set XGPU_URL, or run `xgpu login`.")
    if not resolved_token:
        raise ValueError("Missing XGPU token. Pass --token, set XGPU_TOKEN, or run `xgpu login`.")
    return XgpuConfig(base_url=normalize_api_base(resolved_url), token=resolved_token.strip())
