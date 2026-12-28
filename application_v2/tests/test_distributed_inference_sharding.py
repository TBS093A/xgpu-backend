"""Unit tests for Stage 9 multi-node distributed serving (Pipeline & Tensor Parallelism)."""

from __future__ import annotations

import ast
import json
import re
import socket
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from xgpu.workloads.base import AssignmentContext, WorkloadError
from xgpu.workloads.inference_server import InferenceServer, InferenceServerParams
from xgpu.workloads.script_runner import extract_command_args
from xgpu.workloads.sharding import (
    PeerCapacity,
    ShardingStrategy,
    build_shard_plan,
    compute_shard_weights,
    partition_layers,
    read_model_architecture_info,
    select_shard_files,
)

DIST_SERVE = Path(__file__).resolve().parents[1] / "xgpu" / "workloads" / "inference_scripts" / "distributed_serve.py"


def _dist_helpers() -> dict:
    tree = ast.parse(DIST_SERVE.read_text(encoding="utf-8"))
    want_funcs = {"_partition_layers_local", "_is_key_for_stage", "_recv_exact", "_send_msg", "_recv_msg"}
    want_consts = {"_LAYER_RE"}
    keep = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in want_funcs)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", "") in want_consts for t in node.targets)
        )
    ]
    ns: dict = {"re": re, "json": json, "struct": struct}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "distributed_serve.py", "exec"), ns)
    return ns


def _heterogeneous_peers() -> list[PeerCapacity]:
    return [
        PeerCapacity(
            rank=0,
            server_id=4,
            server_name="windows-desktop-001",
            address="192.168.1.10",
            gpu_memory_mb=6138,
            gpu_name="NVIDIA RTX A2000",
            ram_mb=32460,
        ),
        PeerCapacity(
            rank=1,
            server_id=5,
            server_name="windows-desktop-000",
            address="192.168.1.11",
            gpu_memory_mb=4096,
            gpu_name="NVIDIA GeForce GTX 960M",
            ram_mb=32665,
        ),
    ]


def test_capacity_aware_pipeline_weights_favor_stronger_gpu():
    peers = _heterogeneous_peers()
    weights = compute_shard_weights(peers, strategy=ShardingStrategy.PIPELINE, requested_weights="auto")
    assert len(weights) == 2
    assert pytest.approx(sum(weights), rel=1e-6) == 1.0
    # RTX A2000 (6138 MB) should receive ~61-62% and GTX 960M (4096 MB) ~38-39%
    assert 0.58 < weights[0] < 0.65
    assert 0.35 < weights[1] < 0.42

    ranges_28 = partition_layers(28, weights)
    assert ranges_28[0][0] == 0
    assert ranges_28[0][1] == ranges_28[1][0]
    assert ranges_28[1][1] == 28
    assert (ranges_28[0][1] - ranges_28[0][0]) > (ranges_28[1][1] - ranges_28[1][0])

    ranges_42 = partition_layers(42, weights)
    assert sum(e - s for s, e in ranges_42) == 42
    assert ranges_42[0][1] == 26 and ranges_42[1] == (26, 42)


def test_custom_shard_weights_normalize_and_partition_cleanly():
    peers = _heterogeneous_peers()
    weights = compute_shard_weights(peers, strategy=ShardingStrategy.PIPELINE, requested_weights=[75, 25])
    assert weights == pytest.approx([0.75, 0.25])
    assert partition_layers(32, weights) == [(0, 24), (24, 32)]


def test_build_shard_plan_enforces_homogeneity_for_strict_tensor_parallelism():
    peers = _heterogeneous_peers()
    with pytest.raises(WorkloadError, match="homogeneous GPUs"):
        build_shard_plan(
            job_id="job-tp-1",
            peers=peers,
            strategy=ShardingStrategy.TENSOR,
            pp_size=1,
            tp_size=2,
            allow_heterogeneous=False,
        )

    plan = build_shard_plan(
        job_id="job-tp-1",
        peers=peers,
        strategy=ShardingStrategy.TENSOR,
        pp_size=1,
        tp_size=2,
        allow_heterogeneous=True,
    )
    assert plan.interconnect == "nccl"
    assert [s.share_pct for s in plan.shards] == [0.5, 0.5]
    assert [s.tp_rank for s in plan.shards] == [0, 1]


def test_select_shard_files_downloads_only_local_stage_shards():
    files = [
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    weight_map = {
        "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
        "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
        "model.layers.10.mlp.gate_proj.weight": "model-00002-of-00003.safetensors",
        "model.layers.20.mlp.down_proj.weight": "model-00003-of-00003.safetensors",
        "model.norm.weight": "model-00003-of-00003.safetensors",
        "lm_head.weight": "model-00003-of-00003.safetensors",
    }
    rank0_files = select_shard_files(files, weight_map, rank=0, world_size=2, layer_start=0, layer_end=15)
    assert "model-00001-of-00003.safetensors" in rank0_files
    assert "model-00002-of-00003.safetensors" in rank0_files
    assert "model-00003-of-00003.safetensors" not in rank0_files

    rank1_files = select_shard_files(files, weight_map, rank=1, world_size=2, layer_start=15, layer_end=28)
    assert "model-00003-of-00003.safetensors" in rank1_files
    assert "model-00002-of-00003.safetensors" not in rank1_files
    # Tied embed_tokens stays included for last rank if needed for lm_head
    assert "model-00001-of-00003.safetensors" in rank1_files


def test_read_model_architecture_info_extracts_layers_and_weight_map():
    class FakeStorage:
        def read(self, key: str) -> bytes:
            if key.endswith("config.json"):
                return json.dumps({"text_config": {"num_hidden_layers": 42}}).encode()
            if key.endswith("model.safetensors.index.json"):
                return json.dumps({"weight_map": {"lm_head.weight": "shard-2.safetensors"}}).encode()
            raise FileNotFoundError(key)

    info = read_model_architecture_info(
        FakeStorage(), "1/ai_models/4/", ["config.json", "model.safetensors.index.json"]
    )
    assert info["num_layers"] == 42
    assert info["weight_map"] == {"lm_head.weight": "shard-2.safetensors"}


def test_inference_server_plan_and_assignment_for_2node_pipeline_and_tensor():
    wl = InferenceServer()
    p_pp = InferenceServerParams(
        ai_model_id=2,
        task="text-generation",
        sharding_strategy="pipeline",
        nodes=2,
        shard_weights="auto",
    )
    groups = wl.plan(p_pp)
    assert len(groups) == 1 and len(groups[0].tasks) == 2

    class DummyStorage:
        def presign_get(self, key: str) -> str:
            return f"https://minio.local/{key}"

        def fingerprints(self, prefix: str) -> dict[str, str]:
            return {}

    srv0 = SimpleNamespace(id=4, name="desktop-a2000", address="192.168.1.10", gpu=[{"memory": 6138, "name": "RTX A2000"}], ram="31.7GB")
    srv1 = SimpleNamespace(id=5, name="desktop-960m", address="192.168.1.11", gpu=[{"memory": 4096, "name": "GTX 960M"}], ram="31.9GB")
    peers = (
        SimpleNamespace(task=SimpleNamespace(rank=0), server=srv0),
        SimpleNamespace(task=SimpleNamespace(rank=1), server=srv1),
    )
    stored = {
        **p_pp.model_dump(mode="json"),
        "_model_prefix": "1/ai_models/2/",
        "_model_files": ["config.json", "model.safetensors", "tokenizer.json"],
        "_model_num_layers": 28,
    }
    job = SimpleNamespace(id="job-pp-1234", params=stored)
    a0 = wl.build_assignment(AssignmentContext(job=job, task=peers[0].task, attempt=SimpleNamespace(id=1), storage=DummyStorage(), peers=peers))
    a1 = wl.build_assignment(AssignmentContext(job=job, task=peers[1].task, attempt=SimpleNamespace(id=2), storage=DummyStorage(), peers=peers))

    assert a0.relay is not None
    assert a1.relay is None
    assert a0.progress == {"pattern": r"XGPU_PROGRESS:([0-9]+(?:\.[0-9]+)?)", "kind": "percent"}
    assert a1.progress == {"pattern": r"XGPU_PROGRESS:([0-9]+(?:\.[0-9]+)?)", "kind": "percent"}
    assert a0.network is not None and a1.network is not None
    args0 = extract_command_args(a0.command)
    args1 = extract_command_args(a1.command)
    assert args0["rank"] == 0 and args1["rank"] == 1
    assert args0["distributed"] == args1["distributed"]
    assert args0["distributed"]["strategy"] == "pipeline"
    assert args0["distributed"]["shards"][0]["layer_start"] == 0
    assert args0["distributed"]["shards"][0]["layer_end"] == args0["distributed"]["shards"][1]["layer_start"]
    assert args0["distributed"]["shards"][1]["layer_end"] == 28

    # Tensor parallelism uses torchrun multi-node launcher
    p_tp = InferenceServerParams(
        ai_model_id=2,
        task="text-generation",
        sharding_strategy="tensor",
        nodes=2,
        allow_heterogeneous=True,
    )
    job_tp = SimpleNamespace(id="job-tp-5678", params={**stored, **p_tp.model_dump(mode="json")})
    at0 = wl.build_assignment(AssignmentContext(job=job_tp, task=peers[0].task, attempt=SimpleNamespace(id=3), storage=DummyStorage(), peers=peers))
    at1 = wl.build_assignment(AssignmentContext(job=job_tp, task=peers[1].task, attempt=SimpleNamespace(id=4), storage=DummyStorage(), peers=peers))
    assert "torch.distributed.run" in at0.command[2]
    assert "--nnodes=2" in at0.command[2]
    assert "--rdzv-conf=is_host=true" in at0.command[2]
    assert "--rdzv-conf=is_host=false" in at1.command[2]
    assert at0.env["USE_LIBUV"] == "0"
    assert at1.env["USE_LIBUV"] == "0"
    assert at0.relay is not None
    assert at1.relay is None
    assert "dist.is_nccl_available()" in wl.distributed_script
    assert "_patch_gloo_device_mesh" in wl.distributed_script
    assert "_negotiate_tp_dtype" in wl.distributed_script


def test_distributed_serve_helpers_match_backend_partition_and_framing():
    h = _dist_helpers()
    assert h["_partition_layers_local"](28, [0.62, 0.38]) == partition_layers(28, [0.62, 0.38])
    assert h["_is_key_for_stage"]("model.layers.5.self_attn.q_proj.weight", 0, 2, 0, 17) is True
    assert h["_is_key_for_stage"]("model.layers.20.self_attn.q_proj.weight", 0, 2, 0, 17) is False
    assert h["_is_key_for_stage"]("model.embed_tokens.weight", 1, 2, 17, 28) is True  # tied lm_head fallback
    assert h["_is_key_for_stage"]("model.norm.weight", 0, 2, 0, 17) is False
    assert h["_is_key_for_stage"]("model.norm.weight", 1, 2, 17, 28) is True

    s1, s2 = socket.socketpair()
    try:
        s1.sendall(b"hello-pipeline")
        assert h["_recv_exact"](s2, 14) == b"hello-pipeline"
        h["_send_msg"](s1, {"op": "pong", "ranks": [1, 0], "token_id": 42})
        assert h["_recv_msg"](s2) == {"op": "pong", "ranks": [1, 0], "token_id": 42}
    finally:
        s1.close()
        s2.close()


def test_endpoint_loading_stage_parser_and_node_status():
    from datetime import datetime, timezone

    from xgpu.endpoints.api import _extract_stage_from_log, _node_loading_status

    assert _extract_stage_from_log("foo\nXGPU_STAGE:Loading GPU layers (9/17)\nXGPU_PROGRESS:72.5\n") == (
        "Loading GPU layers (9/17)"
    )
    assert _extract_stage_from_log("xgpu-agent: python 3.12 environment ready\n") == (
        "Python runtime ready — loading model"
    )
    task = SimpleNamespace(id=1, rank=0, status=SimpleNamespace(value="RUNNING"), progress=0.45)
    att = SimpleNamespace(
        id=10,
        server_id=4,
        status=SimpleNamespace(value="RUNNING"),
        progress=0.65,
        ready_at=None,
        log_tail="XGPU_STAGE:Reading stage tensors (120/200)\nXGPU_PROGRESS:65.0\n",
    )
    loading = _node_loading_status(task, att, {4: "windows-desktop-001"})
    assert loading.ready is False
    assert loading.progress == 0.65
    assert loading.server_name == "windows-desktop-001"
    assert loading.stage == "Reading stage tensors (120/200)"

    att.ready_at = datetime.now(timezone.utc)
    ready = _node_loading_status(task, att, {4: "windows-desktop-001"})
    assert ready.ready is True
    assert ready.progress == 1.0
    assert ready.stage == "Ready"

    # Worker rank > 0 does not run the relay (ready_at stays None) but reports Ready / 100%
    worker_task = SimpleNamespace(id=2, rank=1, status=SimpleNamespace(value="RUNNING"), progress=1.0)
    worker_att = SimpleNamespace(
        id=11,
        server_id=5,
        status=SimpleNamespace(value="RUNNING"),
        progress=1.0,
        ready_at=None,
        log_tail="XGPU_STAGE:Ready\nXGPU_PROGRESS:100.0\n",
    )
    worker_status = _node_loading_status(worker_task, worker_att, {5: "windows-desktop-000"}, head_ready=True)
    assert worker_status.ready is True
    assert worker_status.status == "READY"
    assert worker_status.progress == 1.0
