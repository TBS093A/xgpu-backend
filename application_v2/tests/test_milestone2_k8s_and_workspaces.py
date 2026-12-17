"""Tests for Milestone 2: real Kubernetes batch/v1 Job adapter and PostgreSQL-backed GPU Workspaces."""

from __future__ import annotations

import io
import json
from datetime import timedelta
from unittest.mock import patch

from xgpu.clock import utcnow
from xgpu.db import SessionLocal
from xgpu.execution.adapters import KubernetesConnectorExecutionAdapter
from xgpu.execution.ports import DeclarativeJobSpec, ExecutionState
from xgpu.workspaces.service import SqlWorkspaceManager


class _FakeHttpResp(io.BytesIO):
    def __init__(self, body: bytes, content_type: str = "application/json") -> None:
        super().__init__(body)
        self.headers = {"Content-Type": content_type}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_kubernetes_adapter_calls_real_batch_v1_and_pod_endpoints() -> None:
    calls: list[tuple[str, str, dict | None]] = []

    def _fake_urlopen(req, timeout=10.0, context=None):
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        calls.append((req.get_method(), req.full_url, body))
        if req.get_method() == "POST" and "/apis/batch/v1/namespaces/gpu-ns/jobs" in req.full_url:
            return _FakeHttpResp(json.dumps({"metadata": {"name": body["metadata"]["name"]}}).encode())
        if req.get_method() == "GET" and "/apis/batch/v1/namespaces/gpu-ns/jobs/" in req.full_url:
            return _FakeHttpResp(json.dumps({"status": {"succeeded": 1}}).encode())
        if req.get_method() == "GET" and "/api/v1/namespaces/gpu-ns/pods?" in req.full_url:
            return _FakeHttpResp(json.dumps({"items": [{"metadata": {"name": "pod-worker-1"}}]}).encode())
        if req.get_method() == "GET" and "/pods/pod-worker-1/log" in req.full_url:
            return _FakeHttpResp(b"epoch 1 loss=0.12\ndone\n", content_type="text/plain")
        if req.get_method() == "DELETE":
            return _FakeHttpResp(json.dumps({"status": "Success"}).encode())
        raise AssertionError(f"Unexpected request: {req.get_method()} {req.full_url}")

    adapter = KubernetesConnectorExecutionAdapter(
        cluster_uid="prod-k8s",
        namespace="gpu-ns",
        api_server="https://k8s.internal:6443",
        bearer_token="sa-token-xyz",
    )
    spec = DeclarativeJobSpec(
        dispatch_key="disp-k8s-1",
        job_id="job-12345678",
        project_id=1,
        pool_name="default",
        workload_type="lora-finetune",
        image="ghcr.io/tbs093a/xgpu-inference:3",
        command=["python", "train.py"],
        gpu_count=2,
        env={"EPOCHS": "3"},
    )
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        handle, created = adapter.submit(spec)
        assert created is True
        assert handle.device_scheduler == "kubernetes"
        # Verify nvidia.com/gpu limit/request was sent in batch/v1 Job manifest
        post_method, post_url, post_body = calls[0]
        assert post_method == "POST"
        assert "/apis/batch/v1/namespaces/gpu-ns/jobs" in post_url
        container = post_body["spec"]["template"]["spec"]["containers"][0]
        assert container["resources"]["limits"]["nvidia.com/gpu"] == "2"

        reconciled = adapter.reconcile_status("disp-k8s-1")
        assert reconciled.state == ExecutionState.SUCCEEDED

        logs = adapter.fetch_logs("disp-k8s-1")
        assert logs == ["epoch 1 loss=0.12", "done"]

        canceled = adapter.cancel("disp-k8s-1")
        assert canceled.state == ExecutionState.CANCELED
        assert calls[-1][0] == "DELETE"


def test_persistent_gpu_workspaces_api_and_idle_reclaim(api) -> None:
    alice = api.user("ws_alice")
    bob = api.user("ws_bob")

    # Public port exposure is strictly refused
    bad = api.client.post(
        "/workspaces",
        json={"project_id": 1, "kind": "jupyter", "gpu_count": 1, "expose_public_port": True},
        headers=alice,
    )
    assert bad.status_code == 403

    # Launch persistent workspace
    created = api.client.post(
        "/workspaces",
        json={"project_id": 1, "kind": "jupyter", "gpu_count": 1, "idle_timeout_seconds": 120},
        headers=alice,
    )
    assert created.status_code == 201, created.text
    ws = created.json()
    wid = ws["workspace_id"]
    assert ws["state"] == "RUNNING"
    assert ws["proxy_auth_token"].startswith("ws_tok_")

    # Persist a notebook file in the workspace's durable PostgreSQL volume
    put = api.client.put(
        f"/workspaces/{wid}/files",
        json={"path": "notebooks/train.py", "content": "print('hello gpu')"},
        headers=alice,
    )
    assert put.status_code == 200

    # Other user cannot read or touch Alice's workspace
    assert api.client.get(f"/workspaces/{wid}/files", params={"path": "notebooks/train.py"}, headers=bob).status_code == 403

    # Reclaim idle workspace after timeout
    with SessionLocal() as db:
        reclaimed = SqlWorkspaceManager().reclaim_idle(db, utcnow() + timedelta(seconds=300))
        db.commit()
    assert wid in reclaimed

    # Reconnect restores GPU allocation and persisted file stays intact
    rec = api.client.post(f"/workspaces/{wid}/reconnect", headers=alice)
    assert rec.status_code == 200
    assert rec.json()["state"] == "RUNNING"
    assert rec.json()["gpu_allocated"] is True

    read = api.client.get(f"/workspaces/{wid}/files", params={"path": "notebooks/train.py"}, headers=alice)
    assert read.status_code == 200
    assert read.json()["content"] == "print('hello gpu')"

    # Terminate workspace -> subsequent reconnect returns 409
    term = api.client.post(f"/workspaces/{wid}/terminate", headers=alice)
    assert term.status_code == 200
    assert term.json()["state"] == "TERMINATED"
    assert api.client.post(f"/workspaces/{wid}/reconnect", headers=alice).status_code == 409
