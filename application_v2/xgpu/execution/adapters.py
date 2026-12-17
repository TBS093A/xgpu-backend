"""Concrete ExecutionBackend Adapters: Docker Agent and Kubernetes Connector (Stage E5: Z01)."""

from __future__ import annotations

import uuid

from xgpu.execution.ports import (
    BackendKind,
    DeclarativeJobSpec,
    ExecutionHandle,
    ExecutionState,
)


class DockerAgentExecutionAdapter:
    """Adapter dispatching declarative jobs onto XGPU Docker Agent nodes using XGPU DeviceLease authority."""

    def __init__(self, *, default_node: str = "docker-node-01") -> None:
        self._default_node = default_node
        self._handles: dict[str, ExecutionHandle] = {}
        self._logs: dict[str, list[str]] = {}

    @property
    def backend_kind(self) -> BackendKind:
        return BackendKind.DOCKER_AGENT

    def submit(self, spec: DeclarativeJobSpec) -> tuple[ExecutionHandle, bool]:
        if spec.dispatch_key in self._handles:
            return self._handles[spec.dispatch_key], False
        handle = ExecutionHandle(
            dispatch_key=spec.dispatch_key,
            job_id=spec.job_id,
            backend_kind=self.backend_kind,
            external_ref=f"docker-attempt-{uuid.uuid4().hex[:8]}",
            state=ExecutionState.RUNNING,
            device_scheduler="xgpu_device_lease",
            node_name=self._default_node,
            artifacts=[f"s3://xgpu/jobs/{spec.job_id}/output.bin"],
        )
        self._handles[spec.dispatch_key] = handle
        self._logs[spec.dispatch_key] = [f"[docker-agent] started {spec.workload_type} ({spec.image})"]
        return handle, True

    def cancel(self, dispatch_key: str) -> ExecutionHandle:
        handle = self._require(dispatch_key)
        handle.state = ExecutionState.CANCELED
        self._logs[dispatch_key].append("[docker-agent] canceled by control plane")
        return handle

    def reconcile_status(self, dispatch_key: str) -> ExecutionHandle:
        return self._require(dispatch_key)

    def fetch_logs(self, dispatch_key: str) -> list[str]:
        self._require(dispatch_key)
        return list(self._logs.get(dispatch_key, []))

    def list_artifacts(self, dispatch_key: str) -> list[str]:
        return list(self._require(dispatch_key).artifacts)

    def _require(self, dispatch_key: str) -> ExecutionHandle:
        h = self._handles.get(dispatch_key)
        if h is None:
            raise KeyError(f"Unknown Docker dispatch_key {dispatch_key!r}")
        return h


class KubernetesConnectorExecutionAdapter:
    """Adapter delegating declarative job & GPU execution to a connected Kubernetes cluster (Z01 + INF06).

    When ``api_server`` is configured (e.g. via ``from_in_cluster()`` or an explicit Kubernetes API URL),
    calls the real ``batch/v1`` Jobs and ``v1`` Pods REST endpoints. When ``api_server`` is omitted,
    runs in deterministic in-memory simulation mode for unit tests.
    """

    def __init__(
        self,
        *,
        cluster_uid: str,
        namespace: str = "xgpu-workloads",
        api_server: str | None = None,
        bearer_token: str | None = None,
        ca_cert_path: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.cluster_uid = cluster_uid
        self.namespace = namespace
        self.api_server = api_server.rstrip("/") if api_server else None
        self.bearer_token = bearer_token
        self.ca_cert_path = ca_cert_path
        self.timeout = timeout
        self._handles: dict[str, ExecutionHandle] = {}
        self._logs: dict[str, list[str]] = {}
        self.restart_count = 0

    @classmethod
    def from_in_cluster(
        cls,
        *,
        cluster_uid: str = "in-cluster",
        namespace: str | None = None,
    ) -> KubernetesConnectorExecutionAdapter:
        """Build an adapter using standard Kubernetes in-cluster ServiceAccount credentials."""
        import os
        from pathlib import Path

        sa_dir = Path("/var/run/secrets/kubernetes.io/serviceaccount")
        host = os.getenv("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
        port = os.getenv("KUBERNETES_SERVICE_PORT", "443")
        token_path = sa_dir / "token"
        ca_path = sa_dir / "ca.crt"
        ns_path = sa_dir / "namespace"
        resolved_ns = namespace or (ns_path.read_text(encoding="utf-8").strip() if ns_path.exists() else "xgpu-workloads")
        token = token_path.read_text(encoding="utf-8").strip() if token_path.exists() else None
        return cls(
            cluster_uid=cluster_uid,
            namespace=resolved_ns,
            api_server=f"https://{host}:{port}",
            bearer_token=token,
            ca_cert_path=str(ca_path) if ca_path.exists() else None,
        )

    @property
    def backend_kind(self) -> BackendKind:
        return BackendKind.KUBERNETES_CONNECTOR

    def _k8s_request(self, method: str, path: str, body: dict | None = None) -> dict | str:
        import json
        import ssl
        import urllib.request

        assert self.api_server is not None
        headers = {"Accept": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"{self.api_server}{path}", data=data, headers=headers, method=method)
        ctx = ssl.create_default_context(cafile=self.ca_cert_path) if self.ca_cert_path else None
        with urllib.request.urlopen(req, timeout=self.timeout, context=ctx) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8", errors="replace")
            content_type = resp.headers.get("Content-Type", "")
            if "json" in content_type or raw.lstrip().startswith("{"):
                return json.loads(raw)
            return raw

    def _build_job_manifest(self, spec: DeclarativeJobSpec, job_name: str) -> dict:
        resources: dict = {}
        if spec.gpu_count > 0:
            resources = {"limits": {"nvidia.com/gpu": str(spec.gpu_count)}, "requests": {"nvidia.com/gpu": str(spec.gpu_count)}}
        container: dict = {"name": "worker", "image": spec.image}
        if spec.command:
            container["command"] = list(spec.command)
        if spec.env:
            container["env"] = [{"name": k, "value": str(v)} for k, v in sorted(spec.env.items())]
        if resources:
            container["resources"] = resources
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": job_name,
                "namespace": self.namespace,
                "labels": {
                    "app.kubernetes.io/managed-by": "xgpu",
                    "xgpu.io/job-id": spec.job_id[:63],
                },
                "annotations": {"xgpu.io/dispatch-key": spec.dispatch_key},
            },
            "spec": {
                "backoffLimit": 0,
                "template": {
                    "metadata": {"labels": {"xgpu.io/job-id": spec.job_id[:63]}},
                    "spec": {"restartPolicy": "Never", "containers": [container]},
                },
            },
        }

    def submit(self, spec: DeclarativeJobSpec) -> tuple[ExecutionHandle, bool]:
        if spec.dispatch_key in self._handles:
            return self._handles[spec.dispatch_key], False
        pod_name = f"xgpu-{spec.job_id[:8].lower()}-{uuid.uuid4().hex[:6]}"
        node_name = f"{self.cluster_uid}-gpu-worker-0"
        if self.api_server:
            manifest = self._build_job_manifest(spec, pod_name)
            created = self._k8s_request("POST", f"/apis/batch/v1/namespaces/{self.namespace}/jobs", manifest)
            if isinstance(created, dict):
                pod_name = created.get("metadata", {}).get("name") or pod_name
                node_name = None
        handle = ExecutionHandle(
            dispatch_key=spec.dispatch_key,
            job_id=spec.job_id,
            backend_kind=self.backend_kind,
            external_ref=f"k8s://{self.cluster_uid}/{self.namespace}/{pod_name}",
            state=ExecutionState.RUNNING,
            device_scheduler="kubernetes",  # GPU allocation strictly delegated to Kubernetes!
            pod_name=pod_name,
            node_name=node_name,
            artifacts=[f"s3://xgpu/jobs/{spec.job_id}/output.bin"],
        )
        self._handles[spec.dispatch_key] = handle
        self._logs[spec.dispatch_key] = [
            f"[k8s-connector] scheduled job {self.namespace}/{pod_name} (gpus={spec.gpu_count} via kubernetes)"
        ]
        return handle, True

    def simulate_connector_restart(self) -> None:
        """Connector reconnects cleanly keeping existing K8s Job/Pod identity intact (Z01)."""
        self.restart_count += 1

    def mark_pod_status(self, dispatch_key: str, state: ExecutionState) -> ExecutionHandle:
        handle = self._require(dispatch_key)
        handle.state = state
        self._logs[dispatch_key].append(f"[k8s-connector] pod status observed: {state.value}")
        return handle

    def cancel(self, dispatch_key: str) -> ExecutionHandle:
        handle = self._require(dispatch_key)
        if self.api_server and handle.pod_name:
            self._k8s_request(
                "DELETE",
                f"/apis/batch/v1/namespaces/{self.namespace}/jobs/{handle.pod_name}?propagationPolicy=Background",
            )
        handle.state = ExecutionState.CANCELED
        self._logs[dispatch_key].append(f"[k8s-connector] deleted K8s Job for {handle.pod_name}")
        return handle

    def reconcile_status(self, dispatch_key: str) -> ExecutionHandle:
        handle = self._require(dispatch_key)
        if self.api_server and handle.pod_name:
            job_obj = self._k8s_request("GET", f"/apis/batch/v1/namespaces/{self.namespace}/jobs/{handle.pod_name}")
            if isinstance(job_obj, dict):
                status = job_obj.get("status", {})
                if status.get("succeeded", 0) > 0:
                    handle.state = ExecutionState.SUCCEEDED
                elif status.get("failed", 0) > 0:
                    handle.state = ExecutionState.FAILED
                elif status.get("active", 0) > 0:
                    handle.state = ExecutionState.RUNNING
        return handle

    def fetch_logs(self, dispatch_key: str) -> list[str]:
        handle = self._require(dispatch_key)
        if self.api_server and handle.pod_name:
            import urllib.parse

            query = urllib.parse.urlencode({"labelSelector": f"job-name={handle.pod_name}"})
            pods = self._k8s_request("GET", f"/api/v1/namespaces/{self.namespace}/pods?{query}")
            items = pods.get("items", []) if isinstance(pods, dict) else []
            if items:
                actual_pod = items[0].get("metadata", {}).get("name")
                if actual_pod:
                    text = self._k8s_request("GET", f"/api/v1/namespaces/{self.namespace}/pods/{actual_pod}/log")
                    if isinstance(text, str):
                        return text.splitlines()
        return list(self._logs.get(dispatch_key, []))

    def list_artifacts(self, dispatch_key: str) -> list[str]:
        return list(self._require(dispatch_key).artifacts)

    def _require(self, dispatch_key: str) -> ExecutionHandle:
        h = self._handles.get(dispatch_key)
        if h is None:
            raise KeyError(f"Unknown K8s dispatch_key {dispatch_key!r}")
        return h
