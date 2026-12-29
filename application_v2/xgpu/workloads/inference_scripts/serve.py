# A replica of an inference endpoint, run in XGPU_INFERENCE_IMAGE by the inference-server
# workload as ``python -c "ARGS = {...}; <this file>"``. Not imported by the backend.
#
# ARGS:
#   task                    text-generation | embeddings | caption | ocr | classification
#   device                  CUDA | CPU
#   quantization            auto | none | 4bit | 8bit
#   device_map              auto | single
#   gpu_memory_utilization  float (0.1..0.98)
#   model                   directory of the model (a Hugging Face snapshot)
#   requests                directory the agent writes each request into, as <id>.json
#   responses               directory the agent sends back from: <id>.json
#
# The container has no network: the agent relays the requests. The model is loaded once, then
# every request is answered in arrival order until the replica is stopped.

import base64
import io
import json
import os
import signal
import sys
import tempfile
import threading
import time

import torch
import transformers
from transformers import pipeline

args = ARGS  # noqa: F821 - defined by the backend in front of this script

PIPELINES = {
    "text-generation": "text-generation",
    "embeddings": "feature-extraction",
    "caption": "image-to-text",
    "ocr": "image-to-text",
    "classification": "image-classification",
}
DEFAULT_NEW_TOKENS = 1024
MAX_NEW_TOKENS = 8192
MAX_TOP_K = 20
AUTO_QUANT_VRAM_RATIO = 0.78


def device():
    if args["device"] == "CUDA":
        if not torch.cuda.is_available():
            sys.exit("CUDA requested but no GPU is visible in the container")
        return 0
    return -1


def image(data):
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(data["image_base64"]))).convert("RGB")


def _dtype_kwarg_name():
    try:
        major = int(str(getattr(transformers, "__version__", "4")).split(".")[0])
    except ValueError:
        major = 4
    return "dtype" if major >= 5 else "torch_dtype"


def _model_weight_bytes(model_dir):
    """Sum weight file sizes in ``model_dir`` (prefers safetensors over legacy .bin)."""
    safetensors_total = 0
    legacy_total = 0
    for root, _dirs, files in os.walk(model_dir):
        for fname in files:
            path = os.path.join(root, fname)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if fname.endswith(".safetensors"):
                safetensors_total += size
            elif fname.endswith((".bin", ".pt")):
                legacy_total += size
    return safetensors_total or legacy_total


def _cuda_capability(target_device):
    if target_device == -1:
        return None
    try:
        if torch.cuda.is_available():
            return tuple(torch.cuda.get_device_capability(target_device))
    except Exception:
        pass
    return None


def _resolve_quantization(requested, target_device, weight_bytes, vram_bytes, compute_capability=None):
    """Decide quantization mode universally from device VRAM, GPU arch, and model weight size."""
    if target_device == -1:
        return "none"
    mode = str(requested or "auto").lower()
    if mode in ("none", "4bit", "8bit"):
        return mode
    if compute_capability is not None and tuple(compute_capability) < (7, 5):
        return "none"
    if vram_bytes > 0 and weight_bytes > int(vram_bytes * AUTO_QUANT_VRAM_RATIO):
        return "4bit"
    return "none"


def _is_multimodal_config(model_dir):
    """Detect multimodal conditional-generation snapshots (e.g. Gemma 3/4, Qwen-VL, Mllama)."""
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path, encoding="utf-8") as handle:
            cfg = json.load(handle)
    except Exception:
        return False
    has_media = bool(cfg.get("vision_config") or cfg.get("audio_config"))
    if not has_media:
        return False
    archs = cfg.get("architectures") or []
    return bool(cfg.get("text_config")) or any(
        str(a).endswith(("ForConditionalGeneration", "ForMultimodalLM")) for a in archs
    )


def _gpu_vram_budget_bytes(device_idx, utilization):
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
    return int(min(free_bytes * 0.88, total_bytes * utilization))


def _host_ram_budget_mib():
    try:
        import psutil

        return max(1024, int(psutil.virtual_memory().available * 0.80 / (1024 * 1024)))
    except Exception:
        return 16384


def _max_memory_map(utilization):
    util = max(0.2, min(float(utilization), 0.92))
    limits = {}
    for idx in range(torch.cuda.device_count()):
        budget_mib = max(512, _gpu_vram_budget_bytes(idx, util) // (1024 * 1024))
        limits[idx] = f"{budget_mib}MiB"
    limits["cpu"] = f"{_host_ram_budget_mib()}MiB"
    return limits


def _build_quantization_config(quant_mode, compute_dtype):
    from transformers import BitsAndBytesConfig

    if quant_mode == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
            llm_int8_enable_fp32_cpu_offload=True,
        )
    return BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )


def _generation_kwargs(data):
    """Build universal sampling kwargs for both text-only and multimodal generation."""
    kwargs = {"max_new_tokens": _max_new_tokens(data)}
    raw_temp = data.get("temperature")
    if raw_temp is not None:
        temp = float(raw_temp)
        if temp <= 0.0:
            kwargs["do_sample"] = False
        else:
            kwargs["do_sample"] = True
            kwargs["temperature"] = temp
            if data.get("top_p") is not None:
                kwargs["top_p"] = float(data["top_p"])
    return kwargs


def _count_tokens(tokenizer, text):
    """Exact token count via tokenizer when available, else whitespace estimate."""
    text = str(text or "")
    if not text:
        return 0
    if tokenizer is not None:
        try:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            return int(len(encoded))
        except Exception:
            pass
    return len(text.split())


def _peak_vram_mb():
    try:
        if torch.cuda.is_available():
            peak = max(int(torch.cuda.memory_allocated()), int(torch.cuda.max_memory_allocated()))
            return round(peak / (1024 * 1024))
    except Exception:
        pass
    return None


def _build_generation_metrics(prompt_tokens, completion_tokens, started_at, first_token_at, finished_at, peak_vram_mb=None):
    """Build standard OpenAI-compatible ``usage`` + detailed ``timings`` (tok/s, TTFT, ITL)."""
    p_tok = max(0, int(prompt_tokens or 0))
    c_tok = max(0, int(completion_tokens or 0))
    total_s = max(1e-4, float(finished_at) - float(started_at))
    total_ms = total_s * 1000.0
    tok_s = round(c_tok / total_s, 2) if c_tok > 0 else 0.0

    ttft_ms = None
    prefill_ms = None
    decode_ms = None
    decode_tok_s = tok_s
    itl_ms = round(total_ms / c_tok, 2) if c_tok > 0 else None

    if first_token_at is not None and first_token_at >= started_at:
        ttft_ms = round(max(0.0, (float(first_token_at) - float(started_at)) * 1000.0), 2)
        prefill_ms = ttft_ms
        decode_s = max(0.0, float(finished_at) - float(first_token_at))
        decode_ms = round(decode_s * 1000.0, 2)
        if c_tok > 1 and decode_s > 1e-4:
            decode_tok_s = round((c_tok - 1) / decode_s, 2)
            itl_ms = round((decode_s * 1000.0) / (c_tok - 1), 2)
        elif c_tok == 1:
            decode_tok_s = tok_s
            itl_ms = round(total_ms, 2)

    timings = {
        "ttft_ms": ttft_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "total_ms": round(total_ms, 2),
        "tokens_per_second": tok_s,
        "decode_tokens_per_second": decode_tok_s,
        "inter_token_latency_ms": itl_ms,
        "peak_vram_mb": peak_vram_mb,
    }
    usage = {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": p_tok + c_tok,
    }
    return {"usage": usage, "timings": timings}


def answer(run, data):
    task = args["task"]
    if task == "text-generation":
        prompt_text = _text_input(run, data)
        tokenizer = getattr(run, "tokenizer", None)
        prompt_tokens = _count_tokens(tokenizer, prompt_text)
        started_at = time.perf_counter()
        generated = run(
            prompt_text, return_full_text=False, **_generation_kwargs(data)
        )
        finished_at = time.perf_counter()
        text = generated[0]["generated_text"]
        completion_tokens = _count_tokens(tokenizer, text)
        return {
            "text": text,
            **_build_generation_metrics(
                prompt_tokens, completion_tokens, started_at, None, finished_at, _peak_vram_mb()
            ),
        }
    if task == "embeddings":
        vectors = torch.as_tensor(run(str(data["text"]))).squeeze(0)
        pooled = torch.nn.functional.normalize(vectors.mean(dim=0), dim=0)
        return {"embedding": [round(v, 6) for v in pooled.tolist()]}
    if task == "classification":
        top_k = max(1, min(int(data.get("top_k", 5)), MAX_TOP_K))
        return {
            "labels": [
                {"label": r["label"], "score": round(r["score"], 6)}
                for r in run(image(data), top_k=top_k)
            ]
        }
    return {"text": run(image(data))[0]["generated_text"]}  # caption, ocr


def write(name, body):
    """Atomically: the agent sends only complete files."""
    partial = os.path.join(args["responses"], f".{name}.tmp")
    with open(partial, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    os.replace(partial, os.path.join(args["responses"], name))


def _cancel_path(name):
    req_id = name[:-5] if name.endswith(".json") else name
    return os.path.join(args["requests"], f"{req_id}.cancel")


def _is_cancelled(name):
    return os.path.exists(_cancel_path(name))


def _append_chunk(name, tokens, done=False, error=None):
    """Append a JSONL chunk event so the agent relays tokens incrementally during generation."""
    req_id = name[:-5] if name.endswith(".json") else name
    chunks_path = os.path.join(args["responses"], f"{req_id}.chunks.jsonl")
    record = {"tokens": list(tokens), "done": bool(done)}
    if error is not None:
        record["error"] = str(error)[:1000]
    with open(chunks_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


def _extract_prompt(data):
    prompt = str(data.get("prompt") or "")
    if not prompt and isinstance(data.get("messages"), list):
        prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in data["messages"])
    return prompt


def _max_new_tokens(data):
    raw = data.get("max_new_tokens")
    if raw is None:
        raw = data.get("max_tokens")
    if raw is None:
        raw = DEFAULT_NEW_TOKENS
    return max(1, min(int(raw), MAX_NEW_TOKENS))


def _messages(data):
    if isinstance(data.get("messages"), list) and data["messages"]:
        return [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in data["messages"]
        ]
    return [{"role": "user", "content": str(data.get("prompt") or "")}]


def _text_input(run, data):
    """What the model reads: a chat model gets its chat template (an instruct model given bare
    text often answers with its end token at once: an empty reply); any other the plain prompt."""
    tokenizer = getattr(run, "tokenizer", None)
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(_messages(data), tokenize=False, add_generation_prompt=True)
    return _extract_prompt(data)


def _stream_from_thread(streamer, generate_fn, name, *, tokenizer=None, prompt_tokens=0):
    """Run ``generate_fn`` in a daemon thread while draining ``streamer`` into JSONL chunks."""
    worker_error = []

    def _run():
        try:
            generate_fn()
        except Exception as exc:  # pragma: no cover - surfaced to caller
            worker_error.append(exc)

    started_at = time.perf_counter()
    first_token_at = None
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    parts = []
    cancelled = False
    for piece in streamer:
        if _is_cancelled(name):
            cancelled = True
            break
        if piece:
            if first_token_at is None:
                first_token_at = time.perf_counter()
            parts.append(piece)
            _append_chunk(name, [piece], done=False)
    if not cancelled:
        thread.join(timeout=5.0)
    finished_at = time.perf_counter()
    if worker_error and not cancelled:
        raise worker_error[0]
    text = "".join(parts)
    completion_tokens = _count_tokens(tokenizer, text)
    metrics = _build_generation_metrics(
        prompt_tokens, completion_tokens, started_at, first_token_at, finished_at, _peak_vram_mb()
    )
    if cancelled:
        _append_chunk(name, [], done=True, error="Client disconnected")
        return {"text": text, "cancelled": True, **metrics}
    _append_chunk(name, [], done=True)
    return {"text": text, **metrics}


def _answer_transformers_stream(run, data, name):
    from transformers import TextIteratorStreamer

    prompt = _text_input(run, data)
    tokenizer = getattr(run, "tokenizer", None)
    if tokenizer is None:
        out = answer(run, data)
        if out.get("text"):
            _append_chunk(name, [out["text"]], done=True)
        return out
    prompt_tokens = _count_tokens(tokenizer, prompt)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = _generation_kwargs(data)
    return _stream_from_thread(
        streamer,
        lambda: run(prompt, return_full_text=False, streamer=streamer, **gen_kwargs),
        name,
        tokenizer=tokenizer,
        prompt_tokens=prompt_tokens,
    )


def _model_input_device(model):
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return dev
    for param in model.parameters():
        if str(param.device) != "meta":
            return param.device
    return torch.device("cpu")


def _apply_processor_template(processor, messages, enable_thinking):
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _prepare_multimodal_inputs(processor, model, data):
    msgs = _messages(data)
    images = []
    if data.get("image_base64"):
        img = image(data)
        images.append(img)
        last = msgs[-1]
        msgs[-1] = {
            "role": last["role"],
            "content": [{"type": "image"}, {"type": "text", "text": last["content"]}],
        }
    prompt_text = _apply_processor_template(processor, msgs, bool(data.get("enable_thinking", False)))
    if hasattr(processor, "image_processor") or hasattr(processor, "feature_extractor"):
        proc_kwargs = {"text": [prompt_text], "return_tensors": "pt"}
        if images:
            proc_kwargs["images"] = images
        inputs = processor(**proc_kwargs)
    else:
        inputs = processor(prompt_text, return_tensors="pt")
    target_dev = _model_input_device(model)
    return {k: (v.to(target_dev) if hasattr(v, "to") else v) for k, v in inputs.items()}


def _answer_multimodal(engine, data, name):
    from transformers import TextIteratorStreamer

    model, processor = engine
    inputs = _prepare_multimodal_inputs(processor, model, data)
    gen_kwargs = _generation_kwargs(data)
    tokenizer = getattr(processor, "tokenizer", processor)
    prompt_tokens = int(inputs["input_ids"].shape[-1])
    if data.get("stream"):
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        return _stream_from_thread(
            streamer,
            lambda: _generate_inference(model, inputs, gen_kwargs, streamer=streamer),
            name,
            tokenizer=tokenizer,
            prompt_tokens=prompt_tokens,
        )
    started_at = time.perf_counter()
    out_ids = _generate_inference(model, inputs, gen_kwargs)
    finished_at = time.perf_counter()
    completion_tokens = max(0, int(out_ids.shape[-1]) - prompt_tokens)
    text = tokenizer.decode(out_ids[0][prompt_tokens:], skip_special_tokens=True)
    return {
        "text": text,
        **_build_generation_metrics(
            prompt_tokens, completion_tokens, started_at, None, finished_at, _peak_vram_mb()
        ),
    }


def _generate_inference(model, inputs, gen_kwargs, streamer=None):
    call = dict(gen_kwargs)
    if streamer is not None:
        call["streamer"] = streamer
    with torch.inference_mode():
        return model.generate(**inputs, **call)


def _select_dtype(target_device):
    """Choose optimal universal dtype from device capabilities (native sm_80+ bf16 -> fp16 on CUDA, fp32 on CPU)."""
    if target_device == -1:
        return torch.float32
    cap = _cuda_capability(target_device)
    if cap is not None and cap[0] < 8:
        return torch.float16
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _build_vllm_engine():
    try:
        from vllm import EngineArgs, LLMEngine

        engine_args = EngineArgs(
            model=args["model"],
            tensor_parallel_size=int(args.get("tensor_parallel_size", 1)),
            pipeline_parallel_size=int(args.get("pipeline_parallel_size", 1)),
            gpu_memory_utilization=float(args.get("gpu_memory_utilization", 0.90)),
        )
        return ("vllm-step", LLMEngine.from_engine_args(engine_args))
    except Exception:
        from vllm import LLM

        return (
            "vllm",
            LLM(
                model=args["model"],
                tensor_parallel_size=int(args.get("tensor_parallel_size", 1)),
                pipeline_parallel_size=int(args.get("pipeline_parallel_size", 1)),
                gpu_memory_utilization=float(args.get("gpu_memory_utilization", 0.90)),
            ),
        )


def _plan_compute_first_device_map(units, vram_budget, task="text-generation"):
    """Compute-first hybrid GPU/CPU device map for models exceeding single-GPU VRAM.

    Oversized untied embedding tables (e.g. per-layer embeddings) and unused media
    encoders are placed on CPU so quantized transformer layers fill GPU 0 first.
    Returns ``None`` when the full model fits within ``vram_budget``.
    """
    if not units or vram_budget <= 0:
        return None
    gpu_limit = int(vram_budget * 0.88)
    total_bytes = _dedup_unit_bytes(units)
    if total_bytes <= gpu_limit:
        return None

    device_map = {}
    remaining = gpu_limit
    tied_device = None

    # 1) Pin oversized untied embeddings & secondary media towers to CPU first.
    deferred = []
    for u in units:
        is_big_embed = u["kind"] == "embedding" and not u.get("tied") and u["bytes"] > int(vram_budget * 0.30)
        is_unused_media = u["kind"] == "media" and task == "text-generation"
        if is_big_embed or is_unused_media:
            device_map[u["name"]] = "cpu"
        else:
            deferred.append(u)

    # 2) Pack tied embeddings/lm_head + small glue modules + decoder layers onto GPU 0.
    priority = {"tied": 0, "other": 1, "layer": 2, "embedding": 3, "media": 4}
    ordered = sorted(
        deferred,
        key=lambda u: (0 if u.get("tied") else priority.get(u["kind"], 3), u.get("order", 0)),
    )
    tied_charged = False
    for u in ordered:
        if u.get("tied"):
            if tied_device is not None:
                device_map[u["name"]] = tied_device
                continue
            cost = u["bytes"]
            if cost <= remaining:
                tied_device = 0
                remaining -= cost
                tied_charged = True
            else:
                tied_device = "cpu"
            device_map[u["name"]] = tied_device
            continue
        cost = u["bytes"]
        if cost <= remaining:
            device_map[u["name"]] = 0
            remaining -= cost
        else:
            device_map[u["name"]] = "cpu"
    _ = tied_charged
    return device_map


def _dedup_unit_bytes(units):
    total = 0
    seen_tied = False
    for u in units:
        if u.get("tied"):
            if seen_tied:
                continue
            seen_tied = True
        total += u["bytes"]
    return total


def _estimate_module_bytes(module, quant, dtype_bytes, is_lm_head=False):
    scale_linear = 0.28 if quant == "4bit" else (0.55 if quant == "8bit" else 1.0)
    total = 0
    for name, param in module.named_parameters():
        raw = param.numel() * dtype_bytes
        if scale_linear < 1.0 and not is_lm_head and param.ndim >= 2 and "embed" not in name and "norm" not in name:
            total += int(raw * scale_linear)
        else:
            total += raw
    for buf in module.buffers():
        total += buf.numel() * max(1, buf.element_size())
    return total


def _collect_placement_units(model, quant, dtype_bytes, tie_embeddings):
    no_split = set(getattr(model, "_no_split_modules", None) or ())
    units = []

    def _walk(mod, prefix):
        cls_name = type(mod).__name__
        low = prefix.lower()
        leaf_name = prefix.rsplit(".", 1)[-1] if prefix else ""
        if prefix and any(tok in leaf_name.lower() for tok in ("vision_tower", "audio_tower", "embed_vision", "embed_audio")):
            units.append({"name": prefix, "bytes": _estimate_module_bytes(mod, quant, dtype_bytes), "kind": "media", "tied": False, "order": len(units)})
            return
        if prefix and cls_name in no_split:
            units.append({"name": prefix, "bytes": _estimate_module_bytes(mod, quant, dtype_bytes), "kind": "layer", "tied": False, "order": len(units)})
            return
        children = list(mod.named_children())
        if not children:
            if not prefix:
                return
            is_embed = isinstance(mod, torch.nn.Embedding) or "embed" in leaf_name.lower()
            is_lm_head = leaf_name == "lm_head"
            is_tied = bool(tie_embeddings and (is_lm_head or leaf_name == "embed_tokens"))
            kind = "embedding" if is_embed else ("other" if ("norm" in low or is_lm_head or "rotary" in low) else "other")
            units.append({
                "name": prefix,
                "bytes": _estimate_module_bytes(mod, quant, dtype_bytes, is_lm_head=is_lm_head),
                "kind": kind,
                "tied": is_tied,
                "order": len(units),
            })
            return
        for pname, param in mod.named_parameters(recurse=False):
            full = f"{prefix}.{pname}" if prefix else pname
            units.append({"name": full, "bytes": param.numel() * dtype_bytes, "kind": "other", "tied": False, "order": len(units)})
        for cname, child in children:
            _walk(child, f"{prefix}.{cname}" if prefix else cname)

    _walk(model, "")
    return units


def _infer_compute_first_device_map(model_cls, model_dir, quant, compute_dtype, vram_bytes, task):
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        tie = bool(
            getattr(cfg, "tie_word_embeddings", False)
            or getattr(getattr(cfg, "text_config", None), "tie_word_embeddings", False)
        )
        dtype_bytes = 2 if compute_dtype in (torch.bfloat16, torch.float16) else 4
        with init_empty_weights():
            meta = model_cls.from_config(cfg)
        units = _collect_placement_units(meta, quant, dtype_bytes, tie)
        planned = _plan_compute_first_device_map(units, vram_bytes, task=task)
        if planned is not None:
            gpu_n = sum(1 for v in planned.values() if v == 0)
            cpu_n = sum(1 for v in planned.values() if v == "cpu")
            print(f"Compute-first device_map: gpu_units={gpu_n} cpu_units={cpu_n}", flush=True)
        return planned
    except Exception as exc:
        print(f"Compute-first device_map skipped ({exc}); using accelerate auto", flush=True)
        return None


def _build_load_options(target_device, compute_dtype):
    vram_bytes = _gpu_vram_budget_bytes(0, float(args.get("gpu_memory_utilization", 0.90))) if target_device != -1 else 0
    weight_bytes = _model_weight_bytes(args["model"])
    quant = _resolve_quantization(
        args.get("quantization", "auto"),
        target_device,
        weight_bytes,
        vram_bytes,
        compute_capability=_cuda_capability(target_device),
    )
    device_map_mode = str(args.get("device_map", "auto")).lower()
    use_device_map = target_device != -1 and (
        device_map_mode == "auto" or quant in ("4bit", "8bit") or (vram_bytes > 0 and weight_bytes > vram_bytes)
    )

    model_kwargs = {"local_files_only": True, "low_cpu_mem_usage": True}
    model_kwargs[_dtype_kwarg_name()] = compute_dtype
    if quant in ("4bit", "8bit"):
        model_kwargs["quantization_config"] = _build_quantization_config(quant, compute_dtype)
    if use_device_map:
        model_kwargs["device_map"] = "auto"
        model_kwargs["max_memory"] = _max_memory_map(float(args.get("gpu_memory_utilization", 0.90)))
        model_kwargs["offload_folder"] = tempfile.mkdtemp(prefix="xgpu-offload-")
        model_kwargs["offload_buffers"] = True
    print(
        f"Loading model: weights={weight_bytes / (1024**3):.2f}GiB vram_budget={vram_bytes / (1024**3):.2f}GiB "
        f"quant={quant} device_map={'auto' if use_device_map else target_device} dtype={compute_dtype}",
        flush=True,
    )
    return model_kwargs, use_device_map, quant, vram_bytes, weight_bytes


def _restore_cpu_tensors(mod, name, wmap):
    saved = {}
    if wmap is None:
        return saved
    names = [n for n, _ in mod.named_parameters(recurse=False)] + [
        n for n, _ in mod.named_buffers(recurse=False)
    ]
    for tname in names:
        key = tname if tname in wmap else (f"{name}.{tname}" if f"{name}.{tname}" in wmap else None)
        if key is not None:
            saved[tname] = wmap[key].to("cpu")
    return saved


def _pin_single_embedding(mod, name, hooks_api):
    AlignDevicesHook, add_hook_to_module, remove_hook_from_module, set_tensor = hooks_api
    hook = getattr(mod, "_hf_hook", None)
    if hook is None:
        return False
    saved = _restore_cpu_tensors(mod, name, getattr(hook, "weights_map", None))
    remove_hook_from_module(mod, recurse=False)
    tensors = list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False))
    for tname, tensor in tensors:
        if tensor.device.type == "meta" and tname in saved:
            set_tensor(mod, tname, "cpu", value=saved[tname])
        elif tensor.device.type != "cpu":
            set_tensor(mod, tname, "cpu")
    add_hook_to_module(
        mod,
        AlignDevicesHook(execution_device=torch.device("cpu"), io_same_device=True, offload=False),
    )
    return True


def _pin_cpu_embeddings_in_place(model):
    """Execute CPU-mapped Embedding tables directly in host RAM instead of streaming them to GPU per token."""
    dmap = getattr(model, "hf_device_map", None)
    if not isinstance(dmap, dict):
        return
    try:
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module, remove_hook_from_module
        from accelerate.utils import set_module_tensor_to_device
    except Exception:
        return
    hooks_api = (AlignDevicesHook, add_hook_to_module, remove_hook_from_module, set_module_tensor_to_device)
    pinned = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Embedding)
        and dmap.get(name) == "cpu"
        and _pin_single_embedding(mod, name, hooks_api)
    ]
    if pinned:
        print(f"Pinned CPU embeddings in-place (zero PCIe weight transfer): {pinned}", flush=True)


def _log_device_map_summary(model):
    dmap = getattr(model, "hf_device_map", None)
    if not isinstance(dmap, dict):
        return
    gpu_n = sum(1 for v in dmap.values() if isinstance(v, int) or str(v).startswith("cuda"))
    cpu_n = sum(1 for v in dmap.values() if str(v) in ("cpu", "disk"))
    alloc_gib = (torch.cuda.memory_allocated(0) / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"Loaded device_map: gpu_modules={gpu_n} cpu_modules={cpu_n} cuda_alloc={alloc_gib:.2f}GiB", flush=True)


def _build_multimodal_engine(target_device, model_kwargs, use_device_map, quant, compute_dtype, vram_bytes, weight_bytes):
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    try:
        processor = AutoProcessor.from_pretrained(args["model"], local_files_only=True)
    except ImportError as exc:
        print(f"AutoProcessor fallback to AutoTokenizer ({exc})", flush=True)
        processor = AutoTokenizer.from_pretrained(args["model"], local_files_only=True)
    if use_device_map and vram_bytes > 0 and weight_bytes > vram_bytes:
        planned = _infer_compute_first_device_map(
            AutoModelForImageTextToText, args["model"], quant, compute_dtype, vram_bytes, args["task"]
        )
        if planned is not None:
            model_kwargs = dict(model_kwargs)
            model_kwargs["device_map"] = planned
            model_kwargs.pop("max_memory", None)
    model = AutoModelForImageTextToText.from_pretrained(args["model"], **model_kwargs)
    if not use_device_map and target_device != -1:
        model = model.to(f"cuda:{target_device}")
    _pin_cpu_embeddings_in_place(model)
    model.eval()
    _log_device_map_summary(model)
    return ("multimodal", (model, processor))


def _emit_progress(pct, stage=None):
    val = max(0.0, min(100.0, float(pct)))
    if stage:
        print(f"XGPU_STAGE:{stage}", flush=True)
    print(f"XGPU_PROGRESS:{val:.1f}", flush=True)


def _track_loading_progress(low=20.0, high=92.0):
    """Context manager wrapping tqdm.auto.tqdm during model loading to emit XGPU_PROGRESS milestones."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        try:
            import tqdm.auto as _tqdm_auto
        except Exception:
            yield
            return
        orig_cls = _tqdm_auto.tqdm
        state = {"last": low - 5.0}

        class _ProgressTqdm(orig_cls):
            def update(self, n=1):
                res = super().update(n)
                total = getattr(self, "total", None)
                if total and total > 0:
                    frac = min(1.0, max(0.0, float(self.n) / float(total)))
                    pct = low + (high - low) * frac
                    if pct - state["last"] >= 4.0 or frac >= 1.0:
                        state["last"] = pct
                        _emit_progress(pct, f"Loading weights ({int(self.n)}/{int(total)})")
                return res

        _tqdm_auto.tqdm = _ProgressTqdm
        try:
            yield
        finally:
            _tqdm_auto.tqdm = orig_cls

    return _ctx()


def _maybe_compile_model(pipe):
    if not args.get("compile_model") or not torch.cuda.is_available():
        return
    try:
        model = getattr(pipe, "model", None)
        if model is None:
            return
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None and hasattr(gen_cfg, "cache_implementation"):
            gen_cfg.cache_implementation = "static"
        model.forward = torch.compile(model.forward, mode="reduce-overhead", fullgraph=False)
        print("Enabled static KV cache + torch.compile(mode='reduce-overhead')", flush=True)
    except Exception as exc:
        print(f"torch.compile skipped ({exc})", flush=True)


def _build_engine():
    runtime = args.get("runtime", "simple-transformers")
    _emit_progress(5, f"Initializing {runtime} runtime")
    if runtime == "vllm":
        return _build_vllm_engine()
    target = device()
    compute_dtype = _select_dtype(target)
    _emit_progress(12, "Planning device map & quantization")
    model_kwargs, use_device_map, quant, vram_bytes, weight_bytes = _build_load_options(target, compute_dtype)
    _emit_progress(18, "Loading model weights")
    with _track_loading_progress(20.0, 92.0):
        if args["task"] == "text-generation" and _is_multimodal_config(args["model"]):
            res = _build_multimodal_engine(target, model_kwargs, use_device_map, quant, compute_dtype, vram_bytes, weight_bytes)
            _emit_progress(96, "Finalizing multimodal runtime")
            return res
        pipe_model_kwargs = {k: v for k, v in model_kwargs.items() if k != "local_files_only"}
        pipe_kwargs = {
            "model": args["model"],
            "model_kwargs": pipe_model_kwargs,
        }
        if use_device_map:
            pipe_kwargs["device_map"] = "auto"
            pipe_model_kwargs.pop("device_map", None)
        else:
            pipe_kwargs["device"] = target
        try:
            pipe = pipeline(PIPELINES[args["task"]], **pipe_kwargs)
            _maybe_compile_model(pipe)
            res = ("transformers", pipe)
            _emit_progress(96, "Finalizing transformers pipeline")
            return res
        except ValueError:
            if args["task"] == "text-generation":
                if use_device_map:
                    model_kwargs["device_map"] = "auto"
                res = _build_multimodal_engine(target, model_kwargs, use_device_map, quant, compute_dtype, vram_bytes, weight_bytes)
                _emit_progress(96, "Finalizing multimodal runtime")
                return res
            raise


def _answer_vllm_step(engine, data, name):
    """True incremental token streaming & live cancellation via vLLM LLMEngine.step()."""
    from vllm import SamplingParams

    prompt = _extract_prompt(data)
    tokens = _max_new_tokens(data)
    temp = float(data.get("temperature", 0.7))
    stream = bool(data.get("stream", False))
    req_id = name[:-5] if name.endswith(".json") else name
    started_at = time.perf_counter()
    engine.add_request(req_id, prompt, SamplingParams(max_tokens=tokens, temperature=temp))
    emitted = ""
    cancelled = False
    stats = {"first_token_at": None, "prompt_tokens": 0, "completion_tokens": 0}
    while engine.has_unfinished_requests():
        if _is_cancelled(name):
            try:
                engine.abort_request(req_id)
            except Exception:
                pass
            cancelled = True
            break
        emitted = _drain_vllm_step(engine.step(), req_id, emitted, stream, name, stats)
    finished_at = time.perf_counter()
    if stream:
        _append_chunk(name, [], done=True, error="Client disconnected" if cancelled else None)
    prompt_toks = stats["prompt_tokens"] or len(prompt.split())
    comp_toks = stats["completion_tokens"] or len(emitted.split())
    result = {
        "text": emitted,
        "runtime": "vllm",
        **_build_generation_metrics(
            prompt_toks, comp_toks, started_at, stats["first_token_at"], finished_at, _peak_vram_mb()
        ),
    }
    if cancelled:
        result["cancelled"] = True
    return result


def _drain_vllm_step(step_outputs, req_id, emitted, stream, name, stats):
    for req_out in step_outputs:
        if getattr(req_out, "request_id", None) != req_id:
            continue
        p_ids = getattr(req_out, "prompt_token_ids", None)
        if p_ids is not None:
            stats["prompt_tokens"] = len(p_ids)
        first_out = req_out.outputs[0] if req_out.outputs else None
        if first_out is not None and getattr(first_out, "token_ids", None) is not None:
            stats["completion_tokens"] = len(first_out.token_ids)
        full_text = first_out.text if first_out is not None else ""
        delta = full_text[len(emitted) :]
        if delta:
            if stats["first_token_at"] is None:
                stats["first_token_at"] = time.perf_counter()
            emitted = full_text
            if stream:
                _append_chunk(name, [delta], done=False)
        if getattr(req_out, "finished", False):
            break
    return emitted


def _answer_vllm(engine, data, name):
    from vllm import SamplingParams

    prompt = _extract_prompt(data)
    tokens = _max_new_tokens(data)
    temp = float(data.get("temperature", 0.7))
    stream = bool(data.get("stream", False))
    started_at = time.perf_counter()
    outputs = engine.generate([prompt], SamplingParams(max_tokens=tokens, temperature=temp))
    finished_at = time.perf_counter()
    req_out = outputs[0] if outputs else None
    first_out = req_out.outputs[0] if req_out and req_out.outputs else None
    text = first_out.text if first_out is not None else ""
    prompt_toks = len(getattr(req_out, "prompt_token_ids", None) or ()) or len(prompt.split())
    comp_toks = len(getattr(first_out, "token_ids", None) or ()) or len(text.split())
    if stream:
        _append_chunk(name, [text] if text else [], done=True)
    return {
        "text": text,
        "runtime": "vllm",
        **_build_generation_metrics(prompt_toks, comp_toks, started_at, None, finished_at, _peak_vram_mb()),
    }


_STOP_EVENT = threading.Event()
_STOP_FILE = os.environ.get("XGPU_STOP_FILE") or ""


def _on_stop_signal(_signum, _frame):
    _STOP_EVENT.set()


def _should_stop():
    if _STOP_EVENT.is_set():
        return True
    if _STOP_FILE and os.path.exists(_STOP_FILE):
        _STOP_EVENT.set()
        return True
    return False


def _dispatch_request(engine_kind, run, payload, name):
    if engine_kind == "vllm-step":
        return _answer_vllm_step(run, payload, name)
    if engine_kind == "vllm":
        return _answer_vllm(run, payload, name)
    if engine_kind == "multimodal":
        return _answer_multimodal(run, payload, name)
    if payload.get("stream") and args["task"] == "text-generation":
        return _answer_transformers_stream(run, payload, name)
    return answer(run, payload)


for _sig in (signal.SIGTERM, signal.SIGINT):
    try:
        signal.signal(_sig, _on_stop_signal)
    except (ValueError, OSError):
        pass

engine_kind, run = _build_engine()
os.makedirs(args["requests"], exist_ok=True)
os.makedirs(args["responses"], exist_ok=True)
_emit_progress(100, "Ready")
print(f"Ready ({engine_kind})", flush=True)
while not _should_stop():
    names = sorted(
        n
        for n in os.listdir(args["requests"])
        if n.endswith(".json") and not n.startswith(".")
    )
    if not names:
        time.sleep(0.05)
        continue
    for name in names:
        if _should_stop():
            break
        path = os.path.join(args["requests"], name)
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            body = {"output": _dispatch_request(engine_kind, run, payload, name)}
        except Exception as exc:  # a bad request must not stop the replica
            body = {"error": f"{type(exc).__name__}: {exc}"[:1000]}
        write(name, body)
        for stale in (path, _cancel_path(name)):
            try:
                os.remove(stale)
            except FileNotFoundError:
                pass
print("Shutting down cleanly", flush=True)
