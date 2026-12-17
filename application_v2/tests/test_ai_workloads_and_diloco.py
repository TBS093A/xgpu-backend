"""Tests for Stage 5/6 AI workloads: batch LLM/text-classification, img2img/ControlNet, DPO/multi-GPU LoRA, and DiLoCo."""

from __future__ import annotations

import math

from xgpu.workloads.ai import command_args
from xgpu.workloads.diloco import AggregationMethod, aggregate_deltas, clip_delta, outer_nesterov_step


def test_batch_inference_supports_llm_generate_and_text_classification(api):
    alice = api.user("alice")
    model = api.ai_model(alice, {"config.json": b"{}", "model.safetensors": b"weights"})
    dataset = api.dataset(alice, {"prompt_1.txt": b"Explain GPUs", "prompt_2.txt": b"Write haiku"})
    node = api.server(alice, capabilities=("batch-inference",))

    llm_resp = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "batch-inference",
            "params": {
                "ai_model_id": model["id"],
                "dataset_id": dataset["id"],
                "task": "llm-generate",
                "system_prompt": "Be concise.",
                "max_new_tokens": 128,
                "temperature": 0.2,
                "use_vllm": True,
            },
        },
    )
    assert llm_resp.status_code == 201, llm_resp.text
    api.schedule()
    assignments = api.heartbeat(node)["assignments"]
    assert len(assignments) == 1
    args = command_args(assignments[0]["command"])
    assert args["task"] == "llm-generate"
    assert args["system_prompt"] == "Be concise."
    assert args["max_new_tokens"] == 128
    assert args["use_vllm"] is True
    assert len(args["items"]) == 2

    cls_resp = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "batch-inference",
            "params": {
                "ai_model_id": model["id"],
                "dataset_id": dataset["id"],
                "task": "text-classification",
                "top_k": 3,
            },
        },
    )
    assert cls_resp.status_code == 201, cls_resp.text


def test_image_generation_img2img_and_controlnet_validation_and_assignment(api):
    alice = api.user("alice")
    base_model = api.ai_model(alice, {"model_index.json": b"{}"}, name="sdxl")
    cn_model = api.ai_model(alice, {"config.json": b"{}"}, name="controlnet-canny")
    images_ds = api.dataset(alice, {"a.png": b"\x89PNG", "b.png": b"\x89PNG"}, name="sketches")
    node = api.server(alice, capabilities=("image-generation",))

    # img2img without input_dataset_id is rejected
    bad_img2img = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "image-generation",
            "params": {"ai_model_id": base_model["id"], "prompts": ["cyberpunk"], "mode": "img2img"},
        },
    )
    assert bad_img2img.status_code == 422

    # controlnet without controlnet_model_id is rejected
    bad_cn = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "image-generation",
            "params": {
                "ai_model_id": base_model["id"],
                "prompts": ["cyberpunk"],
                "mode": "controlnet",
                "input_dataset_id": images_ds["id"],
            },
        },
    )
    assert bad_cn.status_code == 422

    # Valid ControlNet job freezes input images and controlnet model
    ok_cn = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "image-generation",
            "params": {
                "ai_model_id": base_model["id"],
                "prompts": ["cyberpunk city"],
                "mode": "controlnet",
                "input_dataset_id": images_ds["id"],
                "controlnet_model_id": cn_model["id"],
                "controlnet_conditioning_scale": 0.85,
            },
        },
    )
    assert ok_cn.status_code == 201, ok_cn.text
    api.schedule()
    assignments = api.heartbeat(node)["assignments"]
    assert len(assignments) == 1
    args = command_args(assignments[0]["command"])
    assert args["mode"] == "controlnet"
    assert args["controlnet_dir"] == "/work/in/controlnet"
    assert args["controlnet_conditioning_scale"] == 0.85
    assert len(args["items"]) == 2
    assert all("input_image" in item for item in args["items"])


def test_lora_finetune_dpo_and_multi_gpu_torchrun(api):
    alice = api.user("alice")
    model = api.ai_model(alice, {"config.json": b"{}"}, name="llama-tiny")
    ds = api.dataset(
        alice,
        {"prefs.jsonl": b'{"prompt": "hi", "chosen": "hello!", "rejected": "go away"}\n'},
        name="dpo-prefs",
    )
    node = api.server(alice, capabilities=("lora-finetune",), gpu_count=2)

    # Multi-GPU on CPU is rejected
    bad_cpu = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "lora-finetune",
            "params": {"ai_model_id": model["id"], "dataset_id": ds["id"], "device": "CPU", "gpus": 2},
        },
    )
    assert bad_cpu.status_code == 422

    # Valid DPO + 2-GPU job requests gpu_count=2 and launches via torchrun
    ok = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "lora-finetune",
            "params": {
                "ai_model_id": model["id"],
                "dataset_id": ds["id"],
                "objective": "dpo",
                "dpo_beta": 0.2,
                "apply_chat_template": True,
                "gpus": 2,
            },
        },
    )
    assert ok.status_code == 201, ok.text
    api.schedule()
    assignments = api.heartbeat(node)["assignments"]
    assert len(assignments) == 1
    assert assignments[0]["requirements"]["gpu_count"] == 2
    assert "torch.distributed.run" in assignments[0]["command"][2]
    assert "--nproc_per_node=2" in assignments[0]["command"][2]


def test_diloco_workload_submission_and_byzantine_robust_outer_step(api):
    alice = api.user("alice")
    code_ds = api.dataset(alice, {"train_diloco.py": b"print('Progress:1000')\n"}, name="diloco-code")
    data_ds = api.dataset(
        alice,
        {"shard_0.txt": b"a", "shard_1.txt": b"b", "shard_2.txt": b"c", "shard_3.txt": b"d"},
        name="diloco-data",
    )
    node = api.server(alice, capabilities=("diloco",), tasks_limit=2, gpu_count=2)

    resp = api.client.post(
        "/jobs",
        headers=alice,
        json={
            "workload_type": "diloco",
            "params": {
                "code_dataset_id": code_ds["id"],
                "entrypoint": "train_diloco.py",
                "data_dataset_id": data_ds["id"],
                "workers": 2,
                "inner_steps": 50,
                "rounds": 3,
                "aggregation": "trimmed_mean",
                "quorum": 2,
            },
        },
    )
    assert resp.status_code == 201, resp.text
    job = resp.json()
    assert len(job["tasks"]) == 2

    api.schedule()
    assignments = api.heartbeat(node)["assignments"]
    assert len(assignments) == 2
    envs = {a["env"]["XGPU_DILOCO_WORKER_INDEX"]: a["env"] for a in assignments}
    assert set(envs.keys()) == {"0", "1"}
    assert envs["0"]["XGPU_DILOCO_INNER_STEPS"] == "50"
    assert envs["0"]["XGPU_DILOCO_AGGREGATION"] == "trimmed_mean"

    # Pure domain DiLoCo robust aggregation & Nesterov outer step tests
    clipped = clip_delta([3.0, 4.0], max_norm=2.5)
    assert math.isclose(math.hypot(*clipped), 2.5, rel_tol=1e-6)

    # Byzantine poisoned worker [1000, -1000] is neutralized by coordinate_median and trimmed_mean
    deltas = [[1.0, 2.0], [1.2, 1.8], [0.8, 2.2], [1.1, 1.9], [1000.0, -1000.0]]
    med = aggregate_deltas(deltas, method=AggregationMethod.COORDINATE_MEDIAN)
    assert med == [1.1, 1.9]

    trimmed = aggregate_deltas(deltas, method=AggregationMethod.TRIMMED_MEAN, trim_fraction=0.2)
    assert math.isclose(trimmed[0], (1.0 + 1.1 + 1.2) / 3, rel_tol=1e-6)
    assert math.isclose(trimmed[1], (1.8 + 1.9 + 2.0) / 3, rel_tol=1e-6)

    # Outer Nesterov step moves weights in direction of -pseudo_gradient
    w_next, v_next = outer_nesterov_step([10.0, 10.0], [0.0, 0.0], [1.0, -1.0], outer_lr=0.5, outer_momentum=0.9)
    assert w_next[0] < 10.0 and w_next[1] > 10.0
    assert v_next == [1.0, -1.0]
