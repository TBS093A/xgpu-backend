"""Zero-dependency HTTP client for the XGPU Control Plane API & Unified MCP."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from .config import XgpuConfig, load_config, normalize_api_base

TERMINAL_JOB_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})


class XgpuError(RuntimeError):
    """Raised when an XGPU API call returns an HTTP or JSON-RPC error."""

    def __init__(self, message: str, status_code: int | None = None, payload: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


def _extract_error_detail(body: bytes, fallback: str) -> tuple[str, Any]:
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        text = body.decode("utf-8", errors="replace").strip()
        return (text or fallback), None
    if isinstance(parsed, dict) and "detail" in parsed:
        detail = parsed["detail"]
        return (detail if isinstance(detail, str) else json.dumps(detail)), parsed
    return fallback, parsed


class XgpuClient:
    """High-level typed client for XGPU Core APIs, OpenAI Serving, and Unified MCP."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        *,
        timeout: float = 60.0,
        config_path: str | None = None,
    ) -> None:
        if base_url and token:
            cfg = XgpuConfig(base_url=normalize_api_base(base_url), token=token.strip())
        else:
            cfg = load_config(base_url=base_url, token=token, path=config_path)
        self.base_url = cfg.base_url
        self.token = cfg.token
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        if params:
            cleaned = {k: v for k, v in params.items() if v is not None}
            if cleaned:
                url = f"{url}?{urllib.parse.urlencode(cleaned, doseq=True)}"

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
            "User-Agent": "xgpu-sdk/0.1.0",
        }
        data: bytes | None = None
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read()
                if not raw:
                    return None
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp else b""
            detail, payload = _extract_error_detail(body, f"HTTP {exc.code} {exc.reason}")
            raise XgpuError(f"XGPU API {method.upper()} {path} failed ({exc.code}): {detail}", exc.code, payload) from exc
        except urllib.error.URLError as exc:
            raise XgpuError(f"XGPU API connection failed ({url}): {exc.reason}") from exc

    # --- Identity, Nodes, Storage & Plugins ----------------------------------------------------

    def me(self) -> dict[str, Any]:
        return self.request("GET", "/users/me")

    def list_nodes(self, *, page: int = 1, limit: int = 50) -> dict[str, Any]:
        return self.request("GET", "/servers", params={"page": page, "limit": limit})

    def storage_stats(self) -> dict[str, Any]:
        return self.request("GET", "/storage/stats")

    def list_plugins(self) -> dict[str, Any]:
        return self.request("GET", "/plugins")

    # --- AI Models & Hugging Face --------------------------------------------------------------

    def list_models(self, *, page: int = 1, limit: int = 50) -> dict[str, Any]:
        return self.request("GET", "/ai/models", params={"page": page, "limit": limit})

    def search_hf(self, query: str, *, task: str | None = None, limit: int = 10) -> dict[str, Any]:
        return self.request("GET", "/ai/models/huggingface/search", params={"q": query, "task": task, "limit": limit})

    def pull_hf(
        self,
        repo_id: str,
        *,
        name: str | None = None,
        revision: str | None = None,
        filename: str | None = None,
        architecture: str | None = None,
        task: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"repo_id": repo_id}
        if name:
            body["name"] = name
        if revision:
            body["revision"] = revision
        if filename:
            body["filename"] = filename
        if architecture:
            body["architecture"] = architecture
        if task:
            body["task"] = task
        return self.request("POST", "/ai/models/huggingface/pull", json_body=body, timeout=180.0)

    # --- Jobs & Live Log Streaming -------------------------------------------------------------

    def submit_job(
        self,
        workload_type: str,
        params: dict[str, Any] | None = None,
        *,
        project_id: int | None = None,
        pool_id: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"workload_type": workload_type, "params": params or {}}
        if project_id is not None:
            body["project_id"] = project_id
        if pool_id is not None:
            body["pool_id"] = pool_id
        return self.request("POST", "/jobs", json_body=body)

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.request("GET", f"/jobs/{job_id}")

    def list_jobs(self, *, page: int = 1, limit: int = 20) -> dict[str, Any]:
        return self.request("GET", "/jobs", params={"page": page, "limit": limit})

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self.request("POST", f"/jobs/{job_id}/cancel")

    def get_job_logs(self, job_id: str) -> list[str]:
        job = self.get_job(job_id)
        lines: list[str] = []
        for task in job.get("tasks") or []:
            for attempt in task.get("attempts") or []:
                log_tail = attempt.get("log_tail")
                if isinstance(log_tail, list):
                    lines.extend(str(x) for x in log_tail)
                elif isinstance(log_tail, str) and log_tail:
                    lines.extend(log_tail.splitlines())
        return lines

    def wait_job(
        self,
        job_id: str,
        *,
        poll_interval: float = 2.0,
        timeout_seconds: float = 3600.0,
        on_update: Callable[[dict[str, Any], list[str]], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        seen_lines = 0
        while True:
            job = self.get_job(job_id)
            lines: list[str] = []
            for task in job.get("tasks") or []:
                for attempt in task.get("attempts") or []:
                    tail = attempt.get("log_tail") or []
                    if isinstance(tail, list):
                        lines.extend(str(x) for x in tail)
                    elif isinstance(tail, str):
                        lines.extend(tail.splitlines())
            new_lines = lines[seen_lines:]
            seen_lines = len(lines)
            if on_update is not None:
                on_update(job, new_lines)
            if str(job.get("status", "")).upper() in TERMINAL_JOB_STATES:
                return job
            if time.monotonic() >= deadline:
                raise XgpuError(f"Timed out waiting for job {job_id} after {timeout_seconds:.0f}s")
            time.sleep(poll_interval)

    # --- Serving, Auto-Optimizer & OpenAI-Compatible Inference ---------------------------------

    def optimize_plan(
        self,
        ai_model_id: int,
        *,
        pool_id: int | None = None,
        target_context_length: int = 4096,
        prefer_throughput: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "ai_model_id": ai_model_id,
            "target_context_length": target_context_length,
            "prefer_throughput": prefer_throughput,
        }
        if pool_id is not None:
            body["pool_id"] = pool_id
        return self.request("POST", "/endpoints/optimize-plan", json_body=body)

    def list_endpoints(self, *, page: int = 1, limit: int = 50) -> dict[str, Any]:
        return self.request("GET", "/endpoints", params={"page": page, "limit": limit})

    def create_endpoint(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/endpoints", json_body=payload)

    def delete_endpoint(self, endpoint_id: int) -> Any:
        return self.request("DELETE", f"/endpoints/{endpoint_id}")

    def chat_completions(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        return self.request(
            "POST",
            "/v1/chat/completions",
            json_body={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=180.0,
        )

    def generate_image(
        self,
        prompt: str,
        *,
        model: str | None = None,
        size: str = "512x512",
        n: int = 1,
        response_format: str = "url",
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "prompt": prompt,
            "size": size,
            "n": n,
            "response_format": response_format,
        }
        if model:
            body["model"] = model
        return self.request("POST", "/v1/images/generations", json_body=body, timeout=300.0)

    # --- Experiments & Eval Arena (LLM-as-a-Judge) ---------------------------------------------

    def arena_rubrics(self) -> dict[str, Any]:
        return self.request("GET", "/experiments/v1/arena/rubrics")

    def run_eval_arena(
        self,
        *,
        name: str,
        endpoint_ids: list[int],
        prompts: list[str] | None = None,
        dataset_id: int | None = None,
        judge_endpoint_id: int | None = None,
        rubric: str = "general",
        max_tokens: int = 256,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": name,
            "endpoint_ids": endpoint_ids,
            "rubric": rubric,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if prompts:
            body["prompts"] = prompts
        if dataset_id is not None:
            body["dataset_id"] = dataset_id
        if judge_endpoint_id is not None:
            body["judge_endpoint_id"] = judge_endpoint_id
        return self.request("POST", "/experiments/v1/arena/run", json_body=body, timeout=300.0)

    # --- Unified Core + Plugin MCP -------------------------------------------------------------

    def list_mcp_tools(self) -> dict[str, Any]:
        return self.request("GET", "/mcp/tools")

    def call_mcp(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.request(
            "POST",
            "/mcp",
            json_body={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments or {}},
            },
            timeout=180.0,
        )
        if isinstance(resp, dict) and resp.get("error"):
            err = resp["error"]
            raise XgpuError(f"MCP error calling {tool_name}: {err.get('message', err)}", payload=err)
        return resp
