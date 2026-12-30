"""Production LoRA/DPO fine-tuning, DRY script runner, and AiModel checkpoint exclusion tests."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from xgpu.workloads.ai import command_args
from xgpu.workloads.script_runner import args_binding, extract_command_args, inline_python_command

FINETUNE_SCRIPT = (
    Path(__file__).resolve().parents[1] / "xgpu" / "workloads" / "inference_scripts" / "finetune.py"
)


def _load_finetune_namespace(
    fake_args: dict,
    *,
    cuda_available: bool = True,
    bf16_supported: bool = False,
    torch_version: str = "2.5.1+cu121",
):
    """Execute finetune.py helpers with lightweight stubs (no torch/transformers required)."""
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = torch_version
    fake_torch.bfloat16 = "bf16"
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    fake_torch.dtype = object
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        is_bf16_supported=lambda: bf16_supported,
    )
    fake_torch.distributed = types.SimpleNamespace(
        is_available=lambda: False,
        is_initialized=lambda: False,
        barrier=lambda: None,
    )
    fake_torch.utils = types.SimpleNamespace(data=types.SimpleNamespace(Dataset=object))
    fake_torch.manual_seed = lambda _seed: None

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = object
    fake_peft.get_peft_model = lambda m, _c: m

    class _Callback:
        pass

    fake_transformers = types.ModuleType("transformers")
    for attr in ("AutoModelForCausalLM", "AutoTokenizer", "DataCollatorForLanguageModeling", "Trainer", "TrainingArguments"):
        setattr(fake_transformers, attr, object)
    fake_transformers.TrainerCallback = _Callback

    import sys

    saved = {k: sys.modules.get(k) for k in ("torch", "peft", "transformers")}
    sys.modules["torch"] = fake_torch
    sys.modules["peft"] = fake_peft
    sys.modules["transformers"] = fake_transformers
    try:
        ns = {"__name__": "xgpu_finetune_under_test", "ARGS": fake_args}
        exec(compile(FINETUNE_SCRIPT.read_text(encoding="utf-8"), str(FINETUNE_SCRIPT), "exec"), ns)
        return ns
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


def test_finetune_precision_selection_is_universal():
    ns_bf16 = _load_finetune_namespace({}, cuda_available=True, bf16_supported=True)
    assert ns_bf16["select_precision"]("cuda") == ("bf16", True, False)
    assert ns_bf16["select_precision"]("cpu") == ("fp32", False, False)

    ns_fp16 = _load_finetune_namespace({}, cuda_available=True, bf16_supported=False)
    assert ns_fp16["select_precision"]("cuda") == ("fp16", False, True)


def test_finetune_dpo_fails_fast_when_trl_missing(monkeypatch):
    ns = _load_finetune_namespace({"dpo_beta": 0.1})
    import builtins

    real_import = builtins.__import__

    def _no_trl(name, *a, **kw):
        if name in ("trl", "datasets"):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _no_trl)
    with pytest.raises(SystemExit, match="DPO objective requires 'trl' and 'datasets'"):
        ns["_build_dpo_trainer"](
            object(), object(), [{"prompt": "p", "chosen": "c", "rejected": "r"}], [], common_kwargs={}, callbacks=[]
        )


def test_finetune_common_training_kwargs_covers_checkpoint_policy_and_fp16():
    ns = _load_finetune_namespace(
        {
            "epochs": 2.0,
            "learning_rate": 1e-4,
            "batch_size": 2,
            "gradient_accumulation": 4,
            "gradient_checkpointing": True,
            "seed": 7,
        }
    )
    kwargs = ns["_common_training_kwargs"](
        hf_staging_dir="/work/out/.hf-checkpoints",
        target="cuda",
        bf16=False,
        fp16=True,
        has_eval=True,
        policy={"save_every_steps": 25, "keep_last": 3, "keep_best_metric": "eval_loss"},
    )
    assert kwargs["fp16"] is True and kwargs["bf16"] is False
    assert kwargs["gradient_checkpointing"] is True
    assert kwargs["save_strategy"] == "steps" and kwargs["save_steps"] == 25
    assert kwargs["eval_strategy"] == "steps" and kwargs["eval_steps"] == 25
    assert kwargs["save_total_limit"] == 3
    assert kwargs["load_best_model_at_end"] is True
    assert kwargs["metric_for_best_model"] == "eval_loss" and kwargs["greater_is_better"] is False


def test_finetune_graceful_stop_callback_triggers_on_stop_file(tmp_path):
    ns = _load_finetune_namespace({})
    stop_file = tmp_path / ".xgpu-stop"
    cb = ns["GracefulStopCallback"](str(stop_file))
    control = types.SimpleNamespace(should_save=False, should_training_stop=False)

    cb.on_step_end(None, None, control)
    assert not cb.triggered and not control.should_save and not control.should_training_stop

    stop_file.write_text("preempted\n", encoding="utf-8")
    cb.on_step_end(None, None, control)
    assert cb.triggered and control.should_save and control.should_training_stop


def test_finetune_checkpoint_commit_callback_is_rank_zero_only(tmp_path, monkeypatch):
    ns = _load_finetune_namespace({})
    staging = tmp_path / "staging"
    ckpt = staging / "checkpoint-10"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter.bin").write_bytes(b"weights")
    ckpts_root = tmp_path / "checkpoints"
    ckpts_root.mkdir()

    state = types.SimpleNamespace(global_step=10, log_history=[{"loss": 0.4}])
    cb = ns["CheckpointCommitCallback"](str(ckpts_root), str(staging), initial_generation=0, keep_last=2)

    # Rank 1 must not touch checkpoints_root
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    cb.on_save(None, state, None)
    assert list(ckpts_root.iterdir()) == []

    # Rank 0 commits generation with world_size=2
    monkeypatch.setenv("RANK", "0")
    cb.on_save(None, state, None)
    manifest_file = ckpts_root / "gen-000001" / "manifest.json"
    assert manifest_file.is_file()
    import json

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["world_size"] == 2 and manifest["status"] == "COMMITTED"


def test_lora_multi_gpu_launcher_uses_unique_work_root_file_and_sys_executable(api):
    alice = api.user("alice")
    model = api.ai_model(alice, ("config.json", "model.safetensors"), name="base-llm")
    ds = api.dataset(alice, {"train.jsonl": b'{"text": "hello world"}\n'}, name="train-data")
    node = api.server(alice, capabilities=("lora-finetune",), gpu_count=2, gpu_memory_mb=16384)

    resp = api.client.post(
        "/jobs",
        json={
            "workload_type": "lora-finetune",
            "params": {
                "ai_model_id": model["id"],
                "dataset_id": ds["id"],
                "gpus": 2,
                "gradient_checkpointing": True,
            },
        },
        headers=alice,
    )
    assert resp.status_code == 201, resp.text
    api.schedule()
    (assignment,) = api.heartbeat(node)["assignments"]
    cmd = assignment["command"]
    assert cmd[:2] == ["python", "-c"]
    assert "torch.distributed.run" in cmd[2]
    assert "tempfile.mkstemp" in cmd[2]
    assert "xgpu_lora_train.py" not in cmd[2]
    parsed = extract_command_args(cmd)
    assert parsed["gradient_checkpointing"] is True and parsed["gpus"] == 2
    assert command_args(cmd)["gpus"] == 2


def test_ai_model_resolution_excludes_checkpoints_subdirectory(api):
    alice = api.user("alice")
    # Simulate a fine-tuned AiModel whose prefix still holds committed checkpoint generations.
    model = api.ai_model(
        alice,
        {
            "config.json": b"{}",
            "adapter_model.safetensors": b"weights",
            "checkpoints/gen-000001/manifest.json": b'{"status":"COMMITTED"}',
            "checkpoints/gen-000001/checkpoint-10/optimizer.pt": b"huge-optimizer",
        },
        name="trained-lora",
    )
    ds = api.dataset(alice, {"doc.txt": b"hello"}, name="texts")
    node = api.server(alice, capabilities=("batch-inference",))

    resp = api.client.post(
        "/jobs",
        json={
            "workload_type": "batch-inference",
            "params": {"ai_model_id": model["id"], "dataset_id": ds["id"], "task": "embeddings"},
        },
        headers=alice,
    )
    assert resp.status_code == 201, resp.text
    api.schedule()
    (assignment,) = api.heartbeat(node)["assignments"]
    input_paths = [item["path"] for item in assignment["inputs"]]
    assert "/work/in/model/config.json" in input_paths
    assert "/work/in/model/adapter_model.safetensors" in input_paths
    assert not any("checkpoints/" in path for path in input_paths)


def test_blender_synthetic_rebases_args_for_native_agents(api):
    alice = api.user("alice")
    model = api.blend_model(alice)
    node = api.server(alice, capabilities=("blender-synthetic",))

    resp = api.client.post(
        "/jobs",
        json={
            "workload_type": "blender-synthetic",
            "params": {"model_id": model["id"], "images": 2, "images_per_task": 2, "device": "CPU"},
        },
        headers=alice,
    )
    assert resp.status_code == 201, resp.text
    api.schedule()
    (assignment,) = api.heartbeat(node)["assignments"]
    expr_idx = assignment["command"].index("--python-expr") + 1
    expr = assignment["command"][expr_idx]
    assert "_xgpu_rebase" in expr and "XGPU_WORK_ROOT" in expr
    assert args_binding({"out": "/work/out"}).startswith("import json, os")
    assert inline_python_command("pass", {"x": "/work/in"})[:2] == ["python", "-c"]


def test_finetune_torch_pt_resume_version_gate():
    assert _load_finetune_namespace({}, torch_version="2.5.1+cu121")["_torch_supports_trainer_pt_resume"]() is False
    assert _load_finetune_namespace({}, torch_version="2.5.1")["_torch_supports_trainer_pt_resume"]() is False
    assert _load_finetune_namespace({}, torch_version="2.6.0")["_torch_supports_trainer_pt_resume"]() is True
    assert _load_finetune_namespace({}, torch_version="2.7.0+cu124")["_torch_supports_trainer_pt_resume"]() is True
    assert _load_finetune_namespace({}, torch_version="invalid")["_torch_supports_trainer_pt_resume"]() is False


def test_finetune_resume_lora_from_safetensors_loads_adapter_and_adjusts_epochs(tmp_path, monkeypatch):
    import json
    import sys

    ns = _load_finetune_namespace({"epochs": 8}, torch_version="2.5.1+cu121")
    ckpt_dir = tmp_path / "checkpoint-12"
    ckpt_dir.mkdir()

    loaded: list[tuple[str, str]] = []
    applied: list[tuple[object, dict]] = []

    fake_peft = types.ModuleType("peft")
    fake_peft.set_peft_model_state_dict = lambda model, state: applied.append((model, state))
    fake_st = types.ModuleType("safetensors")
    fake_st_torch = types.ModuleType("safetensors.torch")

    def _fake_load_file(path: str, device: str = "cpu") -> dict:
        loaded.append((path, device))
        return {"lora_A.weight": [1, 2, 3]}

    fake_st_torch.load_file = _fake_load_file
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_torch)

    # Missing adapter_model.safetensors fails fast
    with pytest.raises(RuntimeError, match="adapter_model.safetensors is missing"):
        ns["_resume_lora_from_safetensors"](object(), str(ckpt_dir), {"num_train_epochs": 8})

    # Normal mid-run resume reduces num_train_epochs by prior_epoch
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"fake-st")
    (ckpt_dir / "trainer_state.json").write_text(json.dumps({"global_step": 12, "epoch": 2.5}), encoding="utf-8")
    dummy_model = object()
    kwargs = {"num_train_epochs": 8}
    meta = ns["_resume_lora_from_safetensors"](dummy_model, str(ckpt_dir), kwargs)
    assert meta == {"resumed_from_step": 12, "resumed_from_epoch": 2.5}
    assert kwargs["num_train_epochs"] == pytest.approx(5.5)
    assert "max_steps" not in kwargs
    assert loaded == [(str(ckpt_dir / "adapter_model.safetensors"), "cpu")]
    assert applied == [(dummy_model, {"lora_A.weight": [1, 2, 3]})]

    # When checkpoint already reached or exceeded total epochs, fall back to max_steps=1
    (ckpt_dir / "trainer_state.json").write_text(json.dumps({"global_step": 40, "epoch": 8.0}), encoding="utf-8")
    kwargs_done = {"num_train_epochs": 8}
    meta_done = ns["_resume_lora_from_safetensors"](dummy_model, str(ckpt_dir), kwargs_done)
    assert meta_done == {"resumed_from_step": 40, "resumed_from_epoch": 8.0}
    assert kwargs_done["max_steps"] == 1
