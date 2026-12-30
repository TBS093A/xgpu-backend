# LoRA / QLoRA fine-tuning of a causal language model (transformers + peft + optional trl DPO),
# run in XGPU_INFERENCE_IMAGE or a native uv venv by the lora-finetune workload as
# ``python -c "ARGS = {...}; <this file>"``. Not imported by the backend.
#
# Prints "Progress:<0..1000>" as training advances and "Metrics:{...}" with each log.
# Supports universal precision selection (bf16 -> fp16 on CUDA -> fp32 on CPU), optional gradient
# checkpointing, rank-0 guarded multi-GPU saving, atomic commit-manifest-last checkpoints, and
# cross-platform graceful preemption via SIGTERM or XGPU_STOP_FILE.

import hashlib
import json
import os
import random
import shutil
import signal
import sys
from datetime import datetime, timezone

import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

args = ARGS  # noqa: F821 - defined by the backend in front of this script


def rank_info() -> tuple[int, int]:
    """Return ``(rank, world_size)`` from torchrun env vars (defaults to single-process 0, 1)."""
    return int(os.environ.get("RANK", "0")), max(1, int(os.environ.get("WORLD_SIZE", "1")))


def is_main_process() -> bool:
    return rank_info()[0] == 0


def _distributed_barrier() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def device() -> str:
    if args["device"] == "CUDA":
        if not torch.cuda.is_available():
            sys.exit("CUDA requested but no GPU is visible in the container")
        return "cuda"
    if args["load_in_4bit"]:
        sys.exit("load_in_4bit needs a CUDA device")
    return "cpu"


def select_precision(target: str) -> tuple[torch.dtype, bool, bool]:
    """Choose ``(torch_dtype, use_bf16, use_fp16)`` universally from device capabilities."""
    if target != "cuda":
        return torch.float32, False, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, True, False
    return torch.float16, False, True


def _format_messages(messages, tokenizer):
    if args.get("apply_chat_template", True) and tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            pass
    return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages if isinstance(m, dict))


def example_text(example, tokenizer=None):
    if isinstance(example, str):
        return example
    if isinstance(example, dict):
        if isinstance(example.get("messages"), list):
            return _format_messages(example["messages"], tokenizer)
        if isinstance(example.get("text"), str):
            return example["text"]
        if isinstance(example.get("prompt"), str) and isinstance(example.get("completion"), str):
            return example["prompt"] + example["completion"]
        if isinstance(example.get("prompt"), str) and isinstance(example.get("chosen"), str):
            return example["prompt"] + example["chosen"]
    return None


def _raw_records():
    records = []
    for path in sorted(os.path.join(args["items"], name) for name in os.listdir(args["items"])):
        with open(path, encoding="utf-8", errors="replace") as handle:
            if path.endswith(".jsonl"):
                records += [json.loads(line) for line in handle if line.strip()]
            elif path.endswith(".json"):
                data = json.load(handle)
                records += data if isinstance(data, list) else [data]
            else:
                records.append(handle.read())
    return records


def examples(tokenizer=None):
    texts = [example_text(rec, tokenizer=tokenizer) for rec in _raw_records()]
    texts = [text for text in texts if text and text.strip()]
    if not texts:
        sys.exit("no training examples: use .txt, .jsonl ({text}, {prompt, completion}, or {messages}) or .json files")
    return texts


def preference_examples():
    pairs = []
    for rec in _raw_records():
        if (
            isinstance(rec, dict)
            and isinstance(rec.get("prompt"), str)
            and isinstance(rec.get("chosen"), str)
            and isinstance(rec.get("rejected"), str)
        ):
            pairs.append({"prompt": rec["prompt"], "chosen": rec["chosen"], "rejected": rec["rejected"]})
    if not pairs:
        sys.exit("no DPO examples: use .jsonl or .json records with {prompt, chosen, rejected}")
    return pairs


def _sha256_file(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def discover_resume_checkpoint(resume_dir: str | None) -> tuple[str | None, int]:
    """Verify a downloaded committed checkpoint generation in ``resume_dir`` before resuming (T02 + T03)."""
    if not resume_dir or not os.path.isdir(resume_dir):
        return None, 0

    def _verified_manifest() -> dict | None:
        manifest_path = os.path.join(resume_dir, "manifest.json")
        if not os.path.isfile(manifest_path):
            return None
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                parsed = json.load(handle)
        except Exception:
            return None
        if parsed.get("status") != "COMMITTED" or not parsed.get("shards"):
            return None
        for shard in parsed["shards"]:
            full = os.path.join(resume_dir, str(shard["path"]).lstrip("/"))
            if not os.path.isfile(full) or _sha256_file(full)[0] != shard.get("sha256"):
                return None
        return parsed

    manifest = _verified_manifest()
    if manifest is None:
        return None, 0
    ckpt_dirs = sorted(
        d
        for d in os.listdir(resume_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(resume_dir, d))
    )
    if not ckpt_dirs:
        return None, 0
    return os.path.join(resume_dir, ckpt_dirs[-1]), int(manifest.get("generation", 0))


def commit_local_generation(
    checkpoints_root: str,
    hf_checkpoint_dir: str,
    *,
    generation: int,
    step: int,
    keep_last: int,
    world_size: int = 1,
    metrics: dict | None = None,
) -> str:
    """Publish a Hugging Face checkpoint into an atomic ``gen-<NNNNNN>`` directory (manifest written last)."""
    gen_dir = os.path.join(checkpoints_root, f"gen-{generation:06d}")
    ckpt_basename = os.path.basename(hf_checkpoint_dir.rstrip(os.sep))
    target_ckpt = os.path.join(gen_dir, ckpt_basename)
    os.makedirs(gen_dir, exist_ok=True)
    if os.path.exists(target_ckpt):
        shutil.rmtree(target_ckpt)
    shutil.copytree(hf_checkpoint_dir, target_ckpt)

    shards = []
    for root, _dirs, files in os.walk(target_ckpt):
        for fname in sorted(files):
            abs_path = os.path.join(root, fname)
            rel_path = os.path.relpath(abs_path, gen_dir).replace(os.sep, "/")
            digest, size = _sha256_file(abs_path)
            shards.append({"path": rel_path, "sha256": digest, "size_bytes": size, "rank": 0})

    manifest = {
        "generation": generation,
        "step": int(step),
        "world_size": max(1, int(world_size)),
        "status": "COMMITTED",
        "shards": shards,
        "metrics": dict(metrics or {}),
        "committed_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp_manifest = os.path.join(gen_dir, ".manifest.json.tmp")
    final_manifest = os.path.join(gen_dir, "manifest.json")
    with open(tmp_manifest, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, sort_keys=True)
    os.replace(tmp_manifest, final_manifest)

    existing_gens = sorted(
        d
        for d in os.listdir(checkpoints_root)
        if d.startswith("gen-") and os.path.isdir(os.path.join(checkpoints_root, d))
    )
    if keep_last >= 1 and len(existing_gens) > keep_last:
        for stale in existing_gens[:-keep_last]:
            shutil.rmtree(os.path.join(checkpoints_root, stale), ignore_errors=True)
    return final_manifest


class Examples(torch.utils.data.Dataset):
    def __init__(self, encoded):
        self.encoded = encoded

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, index):
        return self.encoded[index]


class Report(TrainerCallback):
    def on_log(self, _args, state, _control, logs=None, **_kwargs):
        if not is_main_process():
            return
        if logs:
            print("Metrics:" + json.dumps({"step": state.global_step, **logs}), flush=True)
        if state.max_steps:
            print(f"Progress:{int(1000 * state.global_step / state.max_steps)}", flush=True)


class GracefulStopCallback(TrainerCallback):
    """Triggers an emergency checkpoint save on SIGTERM/SIGINT or ``XGPU_STOP_FILE`` (Windows + Linux)."""

    def __init__(self, stop_file: str | None):
        self.stop_file = stop_file
        self.triggered = False

    def install_signal_handlers(self) -> None:
        def _handle(_signum, _frame):
            self.triggered = True

        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _handle)
                except (ValueError, OSError):
                    pass

    def _check(self, control) -> None:
        if not self.triggered and self.stop_file and os.path.exists(self.stop_file):
            self.triggered = True
        if self.triggered:
            control.should_save = True
            control.should_training_stop = True

    def on_step_end(self, _args, _state, control, **_kwargs):
        self._check(control)
        return control

    def on_substep_end(self, _args, _state, control, **_kwargs):
        self._check(control)
        return control


class CheckpointCommitCallback(TrainerCallback):
    """Wraps each rank-0 Trainer checkpoint save into a commit-manifest-last generation."""

    def __init__(self, checkpoints_root: str, staging_root: str, *, initial_generation: int, keep_last: int):
        self.checkpoints_root = checkpoints_root
        self.staging_root = staging_root
        self.generation = initial_generation
        self.keep_last = keep_last

    def on_save(self, _args, state, _control, **_kwargs):
        if not is_main_process():
            return
        ckpt_dir = os.path.join(self.staging_root, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            return
        self.generation += 1
        last_metrics = state.log_history[-1] if state.log_history else {}
        commit_local_generation(
            self.checkpoints_root,
            ckpt_dir,
            generation=self.generation,
            step=state.global_step,
            keep_last=self.keep_last,
            world_size=rank_info()[1],
            metrics=last_metrics,
        )


def _common_training_kwargs(
    *, hf_staging_dir: str, target: str, bf16: bool, fp16: bool, has_eval: bool, policy: dict
) -> dict:
    save_every_steps = int(policy.get("save_every_steps", args.get("checkpoint_every_steps", 50)))
    keep_last = int(policy.get("keep_last", args.get("checkpoint_keep_last", 2)))
    keep_best_metric = policy.get("keep_best_metric", args.get("checkpoint_keep_best_metric"))
    save_strategy = "steps" if save_every_steps > 0 else "epoch"
    load_best = bool(keep_best_metric and has_eval)
    eval_strategy = (save_strategy if load_best else "epoch") if has_eval else "no"
    kwargs = {
        "output_dir": hf_staging_dir,
        "num_train_epochs": args["epochs"],
        "learning_rate": args["learning_rate"],
        "per_device_train_batch_size": args["batch_size"],
        "per_device_eval_batch_size": args["batch_size"],
        "gradient_accumulation_steps": args["gradient_accumulation"],
        "gradient_checkpointing": bool(args.get("gradient_checkpointing", False)),
        "logging_steps": 1,
        "eval_strategy": eval_strategy,
        "save_strategy": save_strategy,
        "save_total_limit": keep_last,
        "report_to": [],
        "seed": args["seed"],
        "use_cpu": target == "cpu",
        "bf16": bf16,
        "fp16": fp16,
    }
    if save_strategy == "steps":
        kwargs["save_steps"] = save_every_steps
        if eval_strategy == "steps":
            kwargs["eval_steps"] = save_every_steps
    if load_best:
        kwargs["load_best_model_at_end"] = True
        kwargs["metric_for_best_model"] = keep_best_metric
        kwargs["greater_is_better"] = not str(keep_best_metric).endswith("loss")
    return kwargs


def _build_dpo_trainer(model, tokenizer, train_pairs, eval_pairs, *, common_kwargs: dict, callbacks: list):
    try:
        from datasets import Dataset as HfDataset
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        sys.exit(f"DPO objective requires 'trl' and 'datasets' packages in the runtime: {exc}")
    dpo_args = DPOConfig(**common_kwargs, beta=float(args.get("dpo_beta", 0.1)))
    return DPOTrainer(
        model=model,
        args=dpo_args,
        train_dataset=HfDataset.from_list(train_pairs),
        eval_dataset=HfDataset.from_list(eval_pairs) if eval_pairs else None,
        processing_class=tokenizer,
        callbacks=callbacks,
    )


def _load_model(target: str, compute_dtype: torch.dtype):
    dtype_key = "dtype" if int(str(getattr(transformers, "__version__", "4")).split(".")[0]) >= 5 else "torch_dtype"
    options: dict = {"local_files_only": True, dtype_key: compute_dtype}
    if args["load_in_4bit"]:
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype
        )
    model = AutoModelForCausalLM.from_pretrained(args["model"], **options)
    if args.get("gradient_checkpointing"):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return get_peft_model(
        model,
        LoraConfig(
            r=args["lora_r"],
            lora_alpha=args["lora_alpha"],
            lora_dropout=args["lora_dropout"],
            target_modules=args["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )


def _load_splits(objective: str, tokenizer):
    if objective == "dpo":
        raw_pairs = preference_examples()
        random.shuffle(raw_pairs)
        cut = int(len(raw_pairs) * args["eval_fraction"])
        return [], [], raw_pairs[cut:], raw_pairs[:cut]
    texts = examples(tokenizer=tokenizer)
    random.shuffle(texts)
    cut = int(len(texts) * args["eval_fraction"])
    return texts[cut:], texts[:cut], [], []


def _encode_batch(tokenizer, texts: list[str]) -> list[dict]:
    return [tokenizer(text, truncation=True, max_length=args["max_length"]) for text in texts]


def _save_final_artifacts(model, tokenizer, metrics: dict, hf_staging_dir: str) -> None:
    _distributed_barrier()
    if is_main_process():
        shutil.rmtree(hf_staging_dir, ignore_errors=True)
        to_save = model.merge_and_unload() if args["merge"] else model
        to_save.save_pretrained(args["out"])
        tokenizer.save_pretrained(args["out"])
        with open(os.path.join(args["out"], "metrics.json"), "w", encoding="utf-8") as out:
            json.dump(metrics, out)
        print("Metrics:" + json.dumps(metrics), flush=True)
    _distributed_barrier()


def _torch_supports_trainer_pt_resume() -> bool:
    """Transformers >= 4.49 requires torch >= 2.6 to call torch.load on optimizer.pt (CVE-2025-32434)."""
    raw = str(getattr(torch, "__version__", "0.0")).split("+", 1)[0]
    parts = raw.split(".")
    try:
        return (int(parts[0]), int(parts[1])) >= (2, 6)
    except (IndexError, ValueError):
        return False


def _resume_lora_from_safetensors(model, resume_path: str, common_kwargs: dict) -> dict[str, float | int]:
    """Resume LoRA adapter weights via safetensors + JSON trainer_state without calling torch.load (torch 2.5.x)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    adapter_file = os.path.join(resume_path, "adapter_model.safetensors")
    if not os.path.isfile(adapter_file):
        raise RuntimeError(f"Safetensors resume requested but {adapter_file} is missing")
    state_dict = load_file(adapter_file, device="cpu")
    set_peft_model_state_dict(model, state_dict)

    prior_step, prior_epoch = 0, 0.0
    state_path = os.path.join(resume_path, "trainer_state.json")
    if os.path.isfile(state_path):
        with open(state_path, encoding="utf-8") as fh:
            state = json.load(fh)
        prior_step = int(state.get("global_step") or 0)
        prior_epoch = float(state.get("epoch") or 0.0)

    total_epochs = float(common_kwargs.get("num_train_epochs", args["epochs"]))
    remaining_epochs = max(0.0, total_epochs - prior_epoch)
    if remaining_epochs <= 1e-3:
        common_kwargs["max_steps"] = 1
    else:
        common_kwargs["num_train_epochs"] = remaining_epochs
    if is_main_process():
        print(
            f"Resumed LoRA weights via safetensors from {resume_path} "
            f"(prior_step={prior_step}, prior_epoch={prior_epoch:.2f}, remaining_epochs={remaining_epochs:.2f})",
            flush=True,
        )
    return {"resumed_from_step": prior_step, "resumed_from_epoch": round(prior_epoch, 4)}


def main():
    target = device()
    compute_dtype, bf16, fp16 = select_precision(target)
    random.seed(args["seed"])
    torch.manual_seed(args["seed"])

    tokenizer = AutoTokenizer.from_pretrained(args["model"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    objective = args.get("objective", "sft")
    train_texts, eval_texts, train_pairs, eval_pairs = _load_splits(objective, tokenizer)
    train = Examples(_encode_batch(tokenizer, train_texts)) if train_texts else None
    evaluation = Examples(_encode_batch(tokenizer, eval_texts)) if eval_texts else None
    has_eval = bool(eval_pairs) if objective == "dpo" else evaluation is not None

    model = _load_model(target, compute_dtype)

    policy = args.get("checkpoint_policy") or {}
    keep_last = int(policy.get("keep_last", args.get("checkpoint_keep_last", 2)))
    resume_enabled = bool(policy.get("resume_from_latest", args.get("resume_from_checkpoint", True)))
    checkpoints_root = os.path.join(args["out"], "checkpoints")
    hf_staging_dir = os.path.join(args["out"], ".hf-checkpoints")
    os.makedirs(checkpoints_root, exist_ok=True)
    os.makedirs(hf_staging_dir, exist_ok=True)

    resume_path, prior_gen = discover_resume_checkpoint(args.get("resume_dir")) if resume_enabled else (None, 0)
    common_kwargs = _common_training_kwargs(
        hf_staging_dir=hf_staging_dir, target=target, bf16=bf16, fp16=fp16, has_eval=has_eval, policy=policy
    )
    resume_meta: dict[str, float | int] = {}
    trainer_resume_path = resume_path
    if resume_path and not _torch_supports_trainer_pt_resume():
        resume_meta = _resume_lora_from_safetensors(model, resume_path, common_kwargs)
        resume_meta["resumed_from_generation"] = prior_gen
        trainer_resume_path = None
    graceful_stop = GracefulStopCallback(os.environ.get("XGPU_STOP_FILE"))
    graceful_stop.install_signal_handlers()
    callbacks = [
        Report(),
        graceful_stop,
        CheckpointCommitCallback(checkpoints_root, hf_staging_dir, initial_generation=prior_gen, keep_last=keep_last),
    ]
    if objective == "dpo":
        trainer = _build_dpo_trainer(
            model, tokenizer, train_pairs, eval_pairs, common_kwargs=common_kwargs, callbacks=callbacks
        )
    else:
        trainer = Trainer(
            model=model,
            args=TrainingArguments(**common_kwargs),
            train_dataset=train,
            eval_dataset=evaluation,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
            callbacks=callbacks,
        )

    outcome = trainer.train(resume_from_checkpoint=trainer_resume_path)
    if graceful_stop.triggered:
        if is_main_process():
            print("Graceful stop completed after emergency checkpoint commit", flush=True)
        return

    metrics = {
        "train_loss": outcome.training_loss,
        "steps": outcome.global_step + int(resume_meta.get("resumed_from_step", 0)),
        "train_examples": len(train_pairs) if objective == "dpo" else len(train),
        "eval_examples": len(eval_pairs) if objective == "dpo" else (len(evaluation) if evaluation else 0),
        **resume_meta,
    }
    if has_eval:
        metrics["eval_loss"] = trainer.evaluate()["eval_loss"]
    _save_final_artifacts(model, tokenizer, metrics, hf_staging_dir)


if __name__ == "__main__":
    main()
