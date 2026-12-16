"""The xgpu CLI: declarative YAML job specs and parity with the live API."""

from __future__ import annotations

from typing import Any
import pytest
from xgpu.cli import XgpuControlPlaneClient, run_cli
from xgpu.cli import (
    SchemaCompatibilityError,
    load_job_spec,
)


def test_cli_matches_live_api_contract(api) -> None:
    headers = api.user("cli_user")
    scene = api.blend_model(headers, name="cli-scene")

    class TestClientTransport:
        def request(
            self,
            method: str,
            path: str,
            *,
            body: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            merged = {**auth_headers, **(headers or {})}
            resp = api.client.request(method, path, json=body, headers=merged)
            assert resp.status_code < 400, f"{method} {path} -> {resp.status_code}: {resp.text}"
            return resp.json()

    auth_headers = headers
    client = XgpuControlPlaneClient(TestClientTransport())

    spec_yaml = f"""
schema_version: xgpu/v1
workload_type: blender-render
idempotency_key: cli-idem-001
params:
  model_id: {scene['id']}
  frame_start: 1
  frame_end: 1
"""
    # Repeated submit with same idempotency_key deduplicates on live POST /jobs
    j1 = run_cli(["submit", spec_yaml], client)
    j2 = run_cli(["submit", spec_yaml], client)
    assert j1["id"] == j2["id"]

    # status, logs, cancel all pass live FastAPI routes
    st = run_cli(["status", j1["id"]], client)
    assert st["id"] == j1["id"]
    logs = run_cli(["logs", j1["id"]], client)
    assert logs["job_id"] == j1["id"] and isinstance(logs["attempts"], list)
    cancelled = run_cli(["cancel", j1["id"]], client)
    assert cancelled["status"] == "CANCELLED"

    # export-manifest passes live GET /experiments/v1/runs/{run_id}/manifest
    org = api.client.post("/organizations", headers=headers, json={"name": "CLI Org", "slug": "cli-org-4c"}).json()
    proj = api.client.post(
        f"/organizations/{org['id']}/projects",
        headers=headers,
        json={"name": "CLI Proj", "slug": "cli-proj-4c"},
    ).json()
    exp = api.client.post(
        "/experiments/v1/experiments",
        headers=headers,
        json={"project_id": proj["id"], "name": "cli-exp"},
    ).json()
    run_resp = api.client.post(
        f"/experiments/v1/experiments/{exp['id']}/runs",
        headers=headers,
        json={
            "name": "cli-run-1",
            "manifest": {
                "git_sha": "abc1234",
                "image_digest": "sha256:1111",
                "lockfile_digest": "sha256:2222",
                "framework": "pytorch==2.4",
                "cuda_version": "12.4",
                "driver_version": "550.54",
                "params": {"lr": 1e-4},
                "seed": 42,
            },
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    run = run_resp.json()
    exported = run_cli(["export-manifest", run["id"]], client)
    assert exported["run_id"] == run["id"]
    assert exported["manifest"]["git_sha"] == "abc1234"


def test_yaml_spec_idempotency_and_schema_version() -> None:
    yaml_spec = """
schema_version: xgpu/v1
name: lora-run-1
workload_type: lora-finetune
project_id: 7
priority: 10
params:
  base_model: llama-3-8b
  max_steps: 200
"""
    spec = load_job_spec(yaml_spec)
    assert spec.workload_type == "lora-finetune"
    assert spec.params["max_steps"] == 200

    with pytest.raises(SchemaCompatibilityError):
        load_job_spec("schema_version: xgpu/v99\nworkload_type: lora-finetune\nparams:\n  x: 1\n")

    class FakeTransport:
        def __init__(self) -> None:
            self.seen: dict[str, dict[str, Any]] = {}
            self.calls: list[tuple[str, str]] = []

        def request(self, method: str, path: str, *, body=None, headers=None) -> dict[str, Any]:
            self.calls.append((method, path))
            if method == "POST" and path == "/jobs":
                idem = (headers or {}).get("Idempotency-Key", "")
                if idem not in self.seen:
                    self.seen[idem] = {"job_id": f"job-{len(self.seen) + 1}", "idempotency_key": idem}
                return self.seen[idem]
            return {"ok": True, "path": path}

    transport = FakeTransport()
    client = XgpuControlPlaneClient(transport)
    r1 = run_cli(["submit", yaml_spec], client)
    r2 = run_cli(["submit", yaml_spec], client)
    assert r1["job_id"] == r2["job_id"]  # repeated submit with same spec/key deduplicates!
    assert run_cli(["export-manifest", "run-1"], client)["path"] == "/experiments/v1/runs/run-1/manifest"
