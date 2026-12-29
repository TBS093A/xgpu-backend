#!/usr/bin/env python3
"""Live GPU & Control-Plane End-to-End verification suite for XGPU Core.

Designed to run both manually and in CI (`.github/workflows/gpu-live-e2e.yml`) whenever a live
cluster / self-hosted GPU runner is configured via environment variables:

    XGPU_E2E_URL    Base URL of the xgpu API (e.g. https://xgpu.00x097.com/api)
    XGPU_E2E_TOKEN  Personal Access Token with jobs/servers/endpoints/storage scopes

All checks clean up temporary webhooks, endpoints, and API keys they create.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any


class XgpuClient:
    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    def call(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        bearer: str | None = None,
        timeout: int = 45,
    ) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {bearer or self.token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode()
                return resp.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode(errors="replace")

    def mcp(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        code, body = self.call(
            "POST",
            "/mcp",
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments or {}}},
        )
        if code != 200 or not isinstance(body, dict) or "result" not in body or body["result"].get("isError"):
            raise AssertionError(f"MCP {name} failed (HTTP {code}): {body}")
        return body["result"]


def wait_job(client: XgpuClient, job_id: str, timeout_s: int = 360) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_stage = None
    while time.monotonic() < deadline:
        code, job = client.call("GET", f"/jobs/{job_id}")
        assert code == 200, (code, job)
        stage = job.get("stage")
        if stage and stage != last_stage:
            last_stage = stage
            print(f"    [stage] {job['status']} progress={job.get('progress')} {stage}", flush=True)
        if job["status"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            return job
        time.sleep(4)
    raise TimeoutError(f"Job {job_id} did not reach terminal state within {timeout_s}s")


def test_control_plane_and_mcp(client: XgpuClient) -> list[dict[str, Any]]:
    print("[1/5] Checking GPU nodes, agent release detection, storage & Core MCP tools...")
    code, srvs = client.call("GET", "/servers")
    assert code == 200, (code, srvs)
    nodes = srvs["items"] if isinstance(srvs, dict) else srvs
    online = [n for n in nodes if n.get("status") == "ONLINE"]
    print(f"  Nodes: {len(nodes)} total, {len(online)} ONLINE")
    for n in online:
        print(
            f"    #{n['id']} {n['name']} agent={str(n.get('agent_version') or '')[:12]} "
            f"latest={n.get('latest_agent_version')} update_available={n.get('update_available')} "
            f"caps={len(n.get('capabilities') or [])}"
        )

    code, mcp_cat = client.call("GET", "/mcp/tools")
    assert code == 200, (code, mcp_cat)
    names = {t["name"] for t in mcp_cat["tools"]}
    required = {
        "jobs.list_jobs",
        "jobs.get_job",
        "jobs.submit_job",
        "jobs.cancel_job",
        "pipelines.list_pipelines",
        "pipelines.submit_pipeline",
        "pipelines.cancel_pipeline",
        "storage.get_stats",
        "storage.preview_cleanup",
        "storage.run_cleanup",
        "compute.list_pools",
        "experiments.list_experiments",
        "endpoints.list_keys",
        "endpoints.create_key",
        "endpoints.revoke_key",
    }
    missing = sorted(required - names)
    assert not missing, f"Missing Core MCP tools: {missing}"
    print(f"  Core MCP catalog OK ({len(names)} tools)")

    for tool in (
        "storage.get_stats",
        "storage.preview_cleanup",
        "jobs.list_jobs",
        "pipelines.list_pipelines",
        "compute.list_pools",
        "experiments.list_experiments",
    ):
        client.mcp(tool)
    print("  All read-only Core MCP JSON-RPC calls OK")
    return online


def test_webhooks(client: XgpuClient, echo_url: str | None) -> None:
    print("[2/5] Testing Webhooks CRUD, SSRF guard, and live delivery...")
    code, evs = client.call("GET", "/webhooks/events")
    assert code == 200 and len(evs) >= 5, (code, evs)

    code, _ = client.call(
        "POST",
        "/webhooks",
        {"name": "ssrf-check", "url": "http://169.254.169.254/latest", "kind": "generic", "events": ["job.failed"]},
    )
    assert code == 422, f"Expected SSRF rejection 422, got {code}"

    target = echo_url or "https://postman-echo.com/post"
    code, created = client.call(
        "POST",
        "/webhooks",
        {"name": "ci-gpu-e2e-webhook", "url": target, "kind": "generic", "events": ["job.succeeded", "storage.alert"]},
    )
    assert code == 201 and created.get("signing_secret"), (code, created)
    wh_id = created["id"]
    try:
        if echo_url is not None or target.startswith("https://postman-echo.com"):
            code, ping = client.call("POST", f"/webhooks/{wh_id}/test")
            assert code == 200 and ping.get("ok") is True, (code, ping)
            print(f"  Live webhook test ping -> HTTP {ping.get('status_code')} OK")
        code, patched = client.call("PATCH", f"/webhooks/{wh_id}", {"is_active": False})
        assert code == 200 and patched["is_active"] is False
    finally:
        code, _ = client.call("DELETE", f"/webhooks/{wh_id}")
        assert code == 204
    print("  Webhooks CRUD + SSRF + cleanup OK")


def test_gpu_image_generation(client: XgpuClient, online_nodes: list[dict[str, Any]]) -> None:
    print("[3/5] Testing live GPU image-generation (Diffusion) via MCP...")
    if not any("image-generation" in (n.get("capabilities") or []) for n in online_nodes):
        print("  SKIP: no online node with image-generation capability")
        return
    code, models = client.call("GET", "/ai/models?limit=50")
    assert code == 200
    diff = next(
        (m for m in models["items"] if m.get("architecture") == "DIFFUSION" or m.get("task") == "text-to-image"),
        None,
    )
    if diff is None:
        print("  SKIP: no DIFFUSION model in catalog")
        return

    is_fast = any(tok in diff["name"].lower() for tok in ("turbo", "lightning", "lcm", "schnell"))
    res = client.mcp(
        "jobs.submit_job",
        {
            "workload_type": "image-generation",
            "params": {
                "ai_model_id": diff["id"],
                "mode": "txt2img",
                "prompts": ["CI GPU E2E studio render of a geometric crystal cube"],
                "images": 1,
                "images_per_task": 1,
                "steps": 4 if is_fast else 15,
                "guidance_scale": 0.0 if is_fast else 7.0,
                "width": 512,
                "height": 512,
                "seed": 7,
            },
        },
    )
    job_id = res["structuredContent"]["id"]
    job = wait_job(client, job_id, timeout_s=360)
    assert job["status"] == "SUCCEEDED", job
    print(f"  image-generation SUCCEEDED (model={diff['name']}, dataset_id={job.get('result', {}).get('dataset_id')})")


def test_gpu_render_video_pipeline(client: XgpuClient, online_nodes: list[dict[str, Any]]) -> None:
    print("[4/5] Testing live GPU multi-step pipeline (blender-render -> video-encode)...")
    caps = {c for n in online_nodes for c in (n.get("capabilities") or [])}
    if not {"blender-render", "video-encode"}.issubset(caps):
        print("  SKIP: requires online nodes with blender-render and video-encode")
        return
    code, models = client.call("GET", "/3d/models?limit=20")
    assert code == 200
    blend = next((m for m in models["items"] if str(m.get("extension") or "").lower() == "blend" or "cube" in m["name"].lower()), None)
    if blend is None:
        print("  SKIP: no .blend 3D model in catalog")
        return
    code, pipe = client.call(
        "POST",
        "/pipelines",
        {
            "name": "ci-gpu-e2e-render-video",
            "steps": [
                {
                    "workload_type": "blender-render",
                    "params": {
                        "model_id": blend["id"],
                        "frame_start": 1,
                        "frame_end": 2,
                        "frames_per_task": 2,
                        "samples": 4,
                        "resolution_x": 320,
                        "resolution_y": 240,
                    },
                },
                {
                    "workload_type": "video-encode",
                    "params": {"fps": 24, "codec": "H264", "crf": 23},
                },
            ],
        },
    )
    assert code in (200, 201), (code, pipe)
    pipe_id = pipe["id"]
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        code, cur = client.call("GET", f"/pipelines/{pipe_id}")
        assert code == 200
        if cur["status"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            assert cur["status"] == "SUCCEEDED", cur
            print(f"  Pipeline {pipe_id[:8]} SUCCEEDED (blender-render -> video-encode)")
            return
        time.sleep(5)
    raise TimeoutError(f"Pipeline {pipe_id} timed out")


def test_provisions(client: XgpuClient, online_nodes: list[dict[str, Any]]) -> None:
    print("[5/5] Testing remote verify_tools provision on online node...")
    if not online_nodes:
        print("  SKIP: no online GPU node available")
        return
    target = online_nodes[0]
    code, prov = client.call("POST", f"/servers/{target['id']}/provisions", {"kind": "verify_tools", "tools": ["python"]})
    assert code == 200, (code, prov)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        _, cur = client.call("GET", f"/servers/provisions/{prov['id']}")
        if cur["status"] in ("SUCCEEDED", "FAILED"):
            assert cur["status"] == "SUCCEEDED", cur
            print(f"  verify_tools SUCCEEDED on {target['name']}")
            return
        time.sleep(3)
    raise TimeoutError("Provision timed out")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live GPU & Control-Plane E2E suite for XGPU.")
    parser.add_argument("--url", default=os.environ.get("XGPU_E2E_URL", "").strip())
    parser.add_argument("--token", default=os.environ.get("XGPU_E2E_TOKEN", "").strip())
    parser.add_argument("--skip-gpu", action="store_true", help="Run only control-plane, webhooks, and MCP checks.")
    parser.add_argument("--run-provisions", action="store_true", help="Also run remote agent provisioning checks.")
    parser.add_argument("--webhook-echo-url", default=os.environ.get("XGPU_E2E_WEBHOOK_ECHO_URL"))
    args = parser.parse_args()

    if not args.url or not args.token:
        print("XGPU_E2E_URL / XGPU_E2E_TOKEN not configured; skipping live GPU E2E.")
        return 0

    client = XgpuClient(args.url, args.token)
    online = test_control_plane_and_mcp(client)
    test_webhooks(client, args.webhook_echo_url)

    if args.skip_gpu or not online:
        print(f"Skipping GPU workload tests (skip_gpu={args.skip_gpu}, online_nodes={len(online)}).")
    else:
        test_gpu_image_generation(client, online)
        test_gpu_render_video_pipeline(client, online)
        if args.run_provisions:
            test_provisions(client, online)

    print("ALL LIVE E2E CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
