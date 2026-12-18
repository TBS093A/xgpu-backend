"""Tests for hardened AI & distributed workloads:
- Multi-round DiLoCo orchestration (outer Nesterov step, global state handoff, nested entrypoints,
  OFFLINE_ENV, native python_runtime, and job-level metrics.json aggregation).
- Native python_runtime support on pytorch-ddp.
- Universal bf16/fp16 precision & graceful XGPU_STOP_FILE shutdown in serve.py, batch.py, generate.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "xgpu" / "workloads" / "inference_scripts"


def test_diloco_multi_round_orchestration_outer_step_and_nested_entrypoint(api, storage):
    alice = api.user("alice")
    code_ds = api.dataset(
        alice,
        {"src/train_diloco.py": b"print('Progress:1000')\n", "src/utils.py": b"x = 1\n"},
        name="diloco-nested-code",
    )
    data_ds = api.dataset(
        alice,
        {"split/a.txt": b"a", "split/b.txt": b"b"},
        name="diloco-nested-data",
    )
    node = api.server(alice, capabilities=("diloco",), tasks_limit=2, gpu_count=2)

    resp = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "diloco",
            "params": {
                "code_dataset_id": code_ds["id"],
                "entrypoint": "src/train_diloco.py",
                "data_dataset_id": data_ds["id"],
                "workers": 2,
                "inner_steps": 20,
                "rounds": 2,
                "outer_lr": 0.5,
                "outer_momentum": 0.9,
                "aggregation": "mean",
            },
        },
    )
    assert resp.status_code == 201, resp.text
    job_id = resp.json()["id"]

    # Round 0
    api.schedule()
    r0_assignments = api.heartbeat(node)["assignments"]
    assert len(r0_assignments) == 2
    for assign in r0_assignments:
        assert assign["command"][:2] == ["python", "/work/in/code/src/train_diloco.py"]
        assert assign["env"]["HF_HUB_OFFLINE"] == "1"
        assert assign["env"]["TRANSFORMERS_OFFLINE"] == "1"
        assert assign["python"]["torch"]
        input_paths = {i["path"] for i in assign["inputs"]}
        assert "/work/in/code/src/train_diloco.py" in input_paths
        assert "/work/in/code/src/utils.py" in input_paths

    # Simulate round 0 worker deltas + metrics
    for assign in r0_assignments:
        prefix = assign["outputs"]["prefix"]
        worker_idx = int(assign["env"]["XGPU_DILOCO_WORKER_INDEX"])
        delta = [1.0, -2.0] if worker_idx == 0 else [3.0, -4.0]
        storage.put(prefix + "delta.json", json.dumps({"weights": [10.0, 10.0], "delta": delta}).encode())
        storage.put(prefix + "metrics.json", json.dumps({"loss": 1.0 + worker_idx}).encode())
        api.event(node, assign["attempt_id"], status="SUCCEEDED")

    # Job MUST remain RUNNING and enqueue round 1 (2 new tasks = 4 total)
    mid_job = api.job(alice, job_id)
    assert mid_job["status"] == "RUNNING"
    assert len(mid_job["tasks"]) == 4

    # Round 1 workers receive aggregated global/state.json in /work/in/global/
    api.schedule()
    r1_assignments = api.heartbeat(node)["assignments"]
    assert len(r1_assignments) == 2
    for assign in r1_assignments:
        assert assign["env"]["XGPU_DILOCO_ROUND"] == "1"
        input_paths = {i["path"] for i in assign["inputs"]}
        assert "/work/in/global/state.json" in input_paths
        assert "/work/in/global/round_0001.json" in input_paths

    # Verify outer Nesterov step actually updated weights from [10.0, 10.0] with mean delta [2.0, -3.0]
    global_key = f"{mid_job['user_id']}/diloco/{job_id}/global/state.json"
    state = json.loads(storage.read(global_key, 65_536))
    assert state["round"] == 1
    assert state["workers_aggregated"] == 2
    assert math.isclose(state["pseudo_gradient"][0], 2.0, rel_tol=1e-6)
    assert math.isclose(state["pseudo_gradient"][1], -3.0, rel_tol=1e-6)
    assert state["weights"][0] < 10.0 and state["weights"][1] > 10.0

    # Complete round 1 -> job SUCCEEDS with aggregated metrics
    for assign in r1_assignments:
        prefix = assign["outputs"]["prefix"]
        storage.put(prefix + "delta.json", json.dumps({"delta": [0.5, -0.5]}).encode())
        storage.put(prefix + "metrics.json", json.dumps({"loss": 0.4}).encode())
        api.event(node, assign["attempt_id"], status="SUCCEEDED")

    done_job = api.job(alice, job_id)
    assert done_job["status"] == "SUCCEEDED"
    assert done_job["result"]["metrics"]["rounds_completed"] == 2
    assert math.isclose(done_job["result"]["metrics"]["loss"], 0.4, rel_tol=1e-6)


def test_pytorch_ddp_includes_native_python_runtime(api):
    alice = api.user("alice")
    code = api.dataset(alice, {"train.py": b"print('ok')\n"}, name="ddp-native")
    node = api.server(alice, capabilities=("pytorch-ddp",), gpu_count=1)

    res = api.client.post(
        "/jobs",
        headers=alice,
        json={"workload_type": "pytorch-ddp", "params": {"code_dataset_id": code["id"], "nodes": 1}},
    )
    assert res.status_code == 201, res.text
    api.schedule()
    (assign,) = api.heartbeat(node)["assignments"]
    assert assign["python"] is not None
    assert assign["python"]["torch"]
    assert any(p.startswith("transformers==") for p in assign["python"]["packages"])


def test_inference_scripts_use_universal_precision_offline_and_graceful_stop():
    serve_src = (SCRIPTS_DIR / "serve.py").read_text()
    batch_src = (SCRIPTS_DIR / "batch.py").read_text()
    gen_src = (SCRIPTS_DIR / "generate.py").read_text()

    for src in (serve_src, batch_src, gen_src):
        assert "is_bf16_supported" in src
        assert "torch.bfloat16" in src
        assert "torch.float16" in src

    assert "local_files_only" in serve_src
    assert "XGPU_STOP_FILE" in serve_src
    assert "signal.SIGTERM" in serve_src
    assert "local_files_only" in batch_src
    assert "enable_attention_slicing" in gen_src
