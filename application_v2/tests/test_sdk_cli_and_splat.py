"""Tests for .splat 3D model browser preview support, xgpu_sdk/CLI, and GitHub Action entrypoint."""

from __future__ import annotations

import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

SDK_DIR = Path(__file__).resolve().parents[2] / "sdk"


def _load_sdk():
    if str(SDK_DIR) not in sys.path:
        sys.path.insert(0, str(SDK_DIR))
    sdk = importlib.import_module("xgpu_sdk")
    cli = importlib.import_module("xgpu_sdk.cli")
    return sdk.XgpuClient, sdk.XgpuError, sdk.load_config, cli.main


def _make_mock_server() -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    state: dict[str, Any] = {"polls": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        def _dispatch_get(self, path: str) -> None:
            if path == "/api/users/me":
                self._send(200, {"id": 1, "username": "tester", "email": "t@example.com"})
            elif path.startswith("/api/servers"):
                self._send(200, {"items": [{"id": 4, "name": "gpu-01", "status": "ONLINE", "capabilities": ["inference-server"]}]})
            elif path == "/api/storage/stats":
                self._send(200, {"total_bytes": 52428800})
            elif path.startswith("/api/ai/models"):
                self._send(200, {"items": [{"id": 6, "name": "Qwen2.5-1.5B.gguf", "architecture": "LLM", "task": "text-generation"}]})
            elif path.startswith("/api/endpoints"):
                self._send(200, {"items": [{"id": 1, "name": "qwen-fast", "status": "READY", "ready_replicas": 1, "max_replicas": 1}]})
            elif path == "/api/jobs/job-123":
                state["polls"] += 1
                status = "RUNNING" if state["polls"] == 1 else "SUCCEEDED"
                lines = ["stage:downloading"] if state["polls"] == 1 else ["stage:downloading", "stage:done"]
                self._send(200, {"id": "job-123", "workload_type": "image-generation", "status": status, "progress": 1.0, "tasks": [{"attempts": [{"log_tail": lines}]}]})
            elif path == "/api/mcp/tools":
                self._send(200, {"tools": [{"name": "storage.get_stats", "description": "Get MinIO usage"}]})
            elif path == "/api/plugins":
                self._send(200, {"plugins": [{"slug": "infra", "version": "0.13.0", "status": "active"}]})
            else:
                self._send(404, {"detail": f"Not found: {path}"})

        def _dispatch_post(self, path: str, body: dict[str, Any]) -> None:
            if path == "/api/ai/models/huggingface/pull":
                self._send(200, {"id": 9, "repo_id": body["repo_id"]})
            elif path == "/api/jobs":
                self._send(200, {"id": "job-123", "workload_type": body["workload_type"], "status": "QUEUED", "progress": 0.0})
            elif path == "/api/endpoints/optimize-plan":
                self._send(
                    200,
                    {
                        "model": {"id": body["ai_model_id"], "name": "Qwen2.5-1.5B.gguf"},
                        "fit_status": "single_gpu",
                        "vram_estimate": {"total_mb": 1900, "weights_mb": 1400, "kv_cache_mb": 500},
                        "recommended_params": {"runtime": "llama-cpp", "quantization": "none", "kv_cache_quant": "q8_0", "sharding_strategy": "none", "nodes": 1, "shard_weights": "auto"},
                        "placement_nodes": [{"server_name": "gpu-01", "gpu_name": "RTX A2000", "vram_mb": 6144, "weight_pct": 100}],
                        "estimated_speedup": {"expected_tok_s_range": [90, 220], "label": "5x faster"},
                        "recommendations": ["Use llama-cpp CUDA"],
                    },
                )
            elif path == "/api/endpoints":
                self._send(200, {"id": 7, "name": body["name"], "status": "SCALING"})
            elif path == "/api/v1/chat/completions":
                self._send(200, {"choices": [{"message": {"role": "assistant", "content": "Hello from XGPU!"}}]})
            elif path == "/api/experiments/v1/arena/run":
                self._send(
                    200,
                    {
                        "name": body["name"],
                        "rubric": body.get("rubric", "general"),
                        "experiment_id": 42,
                        "leaderboard": [
                            {"rank": 1, "endpoint_id": 1, "endpoint_name": "qwen-fast", "avg_score": 9.4, "avg_latency_ms": 180, "avg_tokens_per_second": 142.5, "pass_rate": 1.0},
                            {"rank": 2, "endpoint_id": 2, "endpoint_name": "qwen-base", "avg_score": 7.8, "avg_latency_ms": 420, "avg_tokens_per_second": 48.0, "pass_rate": 0.9},
                        ],
                    },
                )
            elif path == "/api/mcp":
                self._send(200, {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "ok"}]}})
            else:
                self._send(404, {"detail": f"Not found: {path}"})

        def do_GET(self) -> None:
            state["requests"].append(("GET", self.path))
            self._dispatch_get(self.path)

        def do_POST(self) -> None:
            body = self._read_json()
            state["requests"].append(("POST", self.path, body))
            self._dispatch_post(self.path, body)

        def do_DELETE(self) -> None:
            state["requests"].append(("DELETE", self.path))
            self._send(200, {"deleted": True})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


def test_3d_model_splat_returns_browser_preview_url(api):
    user = api.user("splatuser")
    created = api.client.post(
        "/3d/models",
        headers=user,
        json={"name": "colmap-gaussian", "extension": "splat", "size": "1024"},
    )
    assert created.status_code == 200, created.text
    model_id = created.json()["id"]

    detail = api.client.get(f"/3d/models/{model_id}", headers=user)
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["preview_extension"] == "splat"
    assert body["preview_url"]


def test_sdk_cli_and_github_action_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    XgpuClient, XgpuError, load_config, cli_main = _load_sdk()
    server, origin, state = _make_mock_server()
    cfg_file = tmp_path / "config.json"
    try:
        # 1. Login auto-resolves <origin> -> <origin>/api
        rc = cli_main(["--config", str(cfg_file), "login", "--url", origin, "--token", "pat-demo"])
        assert rc == 0
        cfg = load_config(path=cfg_file)
        assert cfg.base_url == f"{origin}/api"

        # 2. Core CLI commands using persisted config
        for cmd in [
            ["--config", str(cfg_file), "status"],
            ["--config", str(cfg_file), "nodes"],
            ["--config", str(cfg_file), "models"],
            ["--config", str(cfg_file), "plugins"],
            ["--config", str(cfg_file), "pull-hf", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "--file", "q4.gguf"],
            ["--config", str(cfg_file), "submit", "image-generation", "--params", '{"ai_model_id":5}', "--watch", "--poll-interval", "0.01", "--markdown"],
            ["--config", str(cfg_file), "logs", "job-123"],
            ["--config", str(cfg_file), "optimize", "6", "--deploy", "--name", "qwen-opt"],
            ["--config", str(cfg_file), "serve", "list"],
            ["--config", str(cfg_file), "serve", "chat", "qwen-fast", "Hello"],
            ["--config", str(cfg_file), "serve", "delete", "7"],
            ["--config", str(cfg_file), "eval-arena", "--name", "Bench", "--endpoints", "1,2", "--prompt", "Hi", "--rubric", "coding"],
            ["--config", str(cfg_file), "mcp", "list"],
            ["--config", str(cfg_file), "mcp", "call", "storage.get_stats"],
        ]:
            assert cli_main(cmd) == 0, f"CLI failed for {cmd}"

        out = capsys.readouterr().out
        assert "Hello from XGPU!" in out
        assert "XGPU Eval Arena" in out
        assert "XGPU Auto-Optimizer Plan" in out

        # 3. Error handling returns XgpuError
        sdk = XgpuClient(base_url=f"{origin}/api", token="pat-demo")
        with pytest.raises(XgpuError) as exc_info:
            sdk.request("GET", "/does-not-exist")
        assert exc_info.value.status_code == 404

        # 4. Reusable GitHub Action entrypoint (eval-arena + optimize-plan + submit + mcp)
        action_dir = str(SDK_DIR / "action")
        if action_dir not in sys.path:
            sys.path.insert(0, action_dir)
        entrypoint = importlib.import_module("entrypoint")

        gh_out = tmp_path / "gh_output.txt"
        gh_sum = tmp_path / "gh_summary.md"
        base_env = {
            "XGPU_URL": f"{origin}/api",
            "XGPU_TOKEN": "pat-demo",
            "GITHUB_OUTPUT": str(gh_out),
            "GITHUB_STEP_SUMMARY": str(gh_sum),
        }
        assert entrypoint.run_action({**base_env, "INPUT_MODE": "eval-arena", "INPUT_ENDPOINTS": "1,2", "INPUT_PROMPTS_JSON": '["Hi"]', "INPUT_RUBRIC": "coding"}) == 0
        assert entrypoint.run_action({**base_env, "INPUT_MODE": "optimize-plan", "INPUT_AI_MODEL_ID": "6"}) == 0
        assert entrypoint.run_action({**base_env, "INPUT_MODE": "submit", "INPUT_WORKLOAD_TYPE": "image-generation", "INPUT_WATCH": "false"}) == 0
        assert entrypoint.run_action({**base_env, "INPUT_MODE": "mcp", "INPUT_MCP_TOOL": "storage.get_stats"}) == 0

        summary_md = gh_sum.read_text(encoding="utf-8")
        assert "XGPU Eval Arena" in summary_md
        assert "XGPU Auto-Optimizer Plan" in summary_md
        assert "XGPU MCP `storage.get_stats`" in summary_md
        assert "result_json<<" in gh_out.read_text(encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()
