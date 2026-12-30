"""LoRA fine-tuning survives an interruption: checkpoint, resume, export and endpoint invoke."""

from __future__ import annotations

import pytest


def test_lora_interrupt_checkpoint_resume_export_and_endpoint_invoke(api, storage) -> None:
    import hashlib

    from xgpu.workloads.checkpoints import (
        CheckpointManifest,
        CheckpointShard,
        commit_generation_manifest,
        generation_prefix,
    )

    alice = api.user("e2e_lora_user")
    base_model = api.ai_model(alice, ("config.json", "model.safetensors", "tokenizer.json"), name="tiny-llm-base")
    train_data = api.dataset(
        alice,
        {
            "train.jsonl": b'{"prompt":"What is XGPU?","completion":"Distributed GPU platform."}\n',
        },
        name="lora-sft-data",
    )
    node = api.server(
        alice,
        name="gpu-e2e-1",
        capabilities=("lora-finetune", "inference-server"),
        gpu_memory_mb=0,
        tasks_limit=2,
    )

    # 1. Submit LoRA fine-tuning job (merge=True so exported AiModel is directly servable)
    job_resp = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "lora-finetune",
            "params": {
                "ai_model_id": base_model["id"],
                "dataset_id": train_data["id"],
                "device": "CPU",
                "epochs": 2,
                "merge": True,
                "resume_from_checkpoint": True,
                "name": "tiny-llm-lora-ft",
            },
        },
    )
    assert job_resp.status_code == 201, job_resp.text
    job = job_resp.json()

    # 2. Attempt 1 starts training, commits a verified checkpoint generation, then gets interrupted (worker lost)
    api.schedule()
    (a1,) = api.heartbeat(node)["assignments"]
    a1_id = a1["attempt_id"]
    out_prefix = a1["outputs"]["prefix"]
    api.event(node, a1_id, status="RUNNING", progress=0.5)
    shard_bytes = b"ckpt-step-50"
    shard_rel = "checkpoint-50/adapter_model.safetensors"
    storage.put(generation_prefix(out_prefix, 1) + shard_rel, shard_bytes)
    commit_generation_manifest(
        storage,
        out_prefix,
        CheckpointManifest(
            generation=1,
            step=50,
            shards=(
                CheckpointShard(
                    path=shard_rel,
                    sha256=hashlib.sha256(shard_bytes).hexdigest(),
                    size_bytes=len(shard_bytes),
                ),
            ),
            metrics={"loss": 0.42},
        ),
    )
    api.event(node, a1_id, status="FAILED", error="worker preempted after checkpoint-50")

    # 3. Attempt 2 resumes from the committed checkpoint generation and exports the fine-tuned AiModel
    api.schedule()
    (a2,) = api.heartbeat(node)["assignments"]
    assert a2["attempt_id"] != a1_id
    input_paths = [item["path"] for item in a2["inputs"]]
    assert any(p.startswith("/work/in/checkpoints/") and p.endswith("adapter_model.safetensors") for p in input_paths)
    api.event(node, a2["attempt_id"], status="RUNNING", progress=1.0)
    storage.put(out_prefix + "config.json", b'{"architectures":["LlamaForCausalLM"]}')
    storage.put(out_prefix + "model.safetensors", b"MERGED_LORA_WEIGHTS")
    storage.put(out_prefix + "metrics.json", b'{"train_loss": 0.12, "steps": 100}')
    api.event(node, a2["attempt_id"], status="SUCCEEDED")

    done_job = api.job(alice, job["id"])
    assert done_job["status"] == "SUCCEEDED"
    exported_model_id = done_job["result"]["ai_model_id"]
    assert done_job["result"]["merged"] is True
    assert done_job["result"]["metrics"]["train_loss"] == pytest.approx(0.12)

    # 4. Create InferenceEndpoint pointing to the exported fine-tuned AiModel and invoke it
    ep_resp = api.client.post(
        "/endpoints",
        headers=alice,
        json={
            "name": "tiny-llm-lora-endpoint",
            "params": {"ai_model_id": exported_model_id, "task": "text-generation", "device": "CPU"},
        },
    )
    assert ep_resp.status_code == 201, ep_resp.text
    ep = ep_resp.json()

    inv = api.client.post(
        f"/endpoints/{ep['id']}/invoke",
        headers=alice,
        json={"input": {"prompt": "What is XGPU?"}, "wait_seconds": 0},
    )
    assert inv.status_code == 202, inv.text
    req_id = inv.json()["id"]

    # Scale replica up, claim request, and return fine-tuned model output
    api.schedule()  # launches replica job
    api.schedule()  # places replica attempt on worker
    (replica_asgn,) = api.heartbeat(node)["assignments"]
    replica_attempt = replica_asgn["attempt_id"]
    api.event(node, replica_attempt, status="RUNNING")
    claimed = api.client.post(
        f"/agent/v1/attempts/{replica_attempt}/requests",
        headers=node["agent"],
        json={"limit": 1, "wait_seconds": 0},
    )
    assert claimed.status_code == 200 and len(claimed.json()["requests"]) == 1
    assert claimed.json()["requests"][0]["id"] == req_id

    answered = api.client.post(
        f"/agent/v1/attempts/{replica_attempt}/responses",
        headers=node["agent"],
        json={"answers": [{"id": req_id, "output": {"text": "Distributed GPU platform."}}]},
    )
    assert answered.status_code == 200 and answered.json()["accepted"] == [req_id]

    final = api.client.get(f"/endpoints/{ep['id']}/requests/{req_id}", headers=alice).json()
    assert final["status"] == "DONE"
    assert final["output"] == {"text": "Distributed GPU platform."}


def test_finetune_script_contains_safetensors_resume_for_torch_25() -> None:
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[1]
        / "xgpu"
        / "workloads"
        / "inference_scripts"
        / "finetune.py"
    ).read_text(encoding="utf-8")
    assert "_torch_supports_trainer_pt_resume" in script
    assert "_resume_lora_from_safetensors" in script
    assert "adapter_model.safetensors" in script
    compile(script, "finetune.py", "exec")
