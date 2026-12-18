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


def _resolve_quantization(requested, target_device, weight_bytes, vram_bytes):
    """Decide quantization mode universally from device VRAM and model weight size."""
    if target_device == -1:
        return "none"
    mode = str(requested or "auto").lower()
    if mode in ("none", "4bit", "8bit"):
        return mode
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


def answer(run, data):
    task = args["task"]
    if task == "text-generation":
        generated = run(
            _text_input(run, data), return_full_text=False, **_generation_kwargs(data)
        )
        return {"text": generated[0]["generated_text"]}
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


def _stream_from_thread(streamer, generate_fn, name):
    """Run ``generate_fn`` in a daemon thread while draining ``streamer`` into JSONL chunks."""
    worker_error = []

    def _run():
        try:
            generate_fn()
        except Exception as exc:  # pragma: no cover - surfaced to caller
            worker_error.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    parts = []
    cancelled = False
    for piece in streamer:
        if _is_cancelled(name):
            cancelled = True
            break
        if piece:
            parts.append(piece)
            _append_chunk(name, [piece], done=False)
    if not cancelled:
        thread.join(timeout=5.0)
    if worker_error and not cancelled:
        raise worker_error[0]
    if cancelled:
        _append_chunk(name, [], done=True, error="Client disconnected")
        return {"text": "".join(parts), "cancelled": True}
    _append_chunk(name, [], done=True)
    return {"text": "".join(parts)}


def _answer_transformers_stream(run, data, name):
    from transformers import TextIteratorStreamer

    prompt = _text_input(run, data)
    tokenizer = getattr(run, "tokenizer", None)
    if tokenizer is None:
        out = answer(run, data)
        if out.get("text"):
            _append_chunk(name, [out["text"]], done=True)
        return out
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = _generation_kwargs(data)
    return _stream_from_thread(
        streamer,
        lambda: run(prompt, return_full_text=False, streamer=streamer, **gen_kwargs),
        name,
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
    if data.get("stream"):
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        return _stream_from_thread(
            streamer,
            lambda: _generate_inference(model, inputs, gen_kwargs, streamer=streamer),
            name,
        )
    out_ids = _generate_inference(model, inputs, gen_kwargs)
    input_len = inputs["input_ids"].shape[-1]
    text = tokenizer.decode(out_ids[0][input_len:], skip_special_tokens=True)
    return {"text": text}


def _generate_inference(model, inputs, gen_kwargs, streamer=None):
    call = dict(gen_kwargs)
    if streamer is not None:
        call["streamer"] = streamer
    with torch.inference_mode():
        return model.generate(**inputs, **call)


def _select_dtype(target_device):
    """Choose optimal universal dtype from device capabilities (bf16 -> fp16 on CUDA, fp32 on CPU)."""
    if target_device == -1:
        return torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _build_vllm_engine():
    try:
        from vllm import EngineArgs, LLMEngine

        engine_args = EngineArgs(
            model=args["model"],
            tensor_parallel_size=int(args.get("tensor_parallel_size", 1)),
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
                gpu_memory_utilization=float(args.get("gpu_memory_utilization", 0.90)),
            ),
        )


def _build_load_options(target_device, compute_dtype):
    vram_bytes = _gpu_vram_budget_bytes(0, float(args.get("gpu_memory_utilization", 0.90))) if target_device != -1 else 0
    weight_bytes = _model_weight_bytes(args["model"])
    quant = _resolve_quantization(args.get("quantization", "auto"), target_device, weight_bytes, vram_bytes)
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
    print(
        f"Loading model: weights={weight_bytes / (1024**3):.2f}GiB vram_budget={vram_bytes / (1024**3):.2f}GiB "
        f"quant={quant} device_map={'auto' if use_device_map else target_device} dtype={compute_dtype}",
        flush=True,
    )
    return model_kwargs, use_device_map


def _build_multimodal_engine(target_device, model_kwargs, use_device_map):
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    try:
        processor = AutoProcessor.from_pretrained(args["model"], local_files_only=True)
    except ImportError as exc:
        print(f"AutoProcessor fallback to AutoTokenizer ({exc})", flush=True)
        processor = AutoTokenizer.from_pretrained(args["model"], local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(args["model"], **model_kwargs)
    if not use_device_map and target_device != -1:
        model = model.to(f"cuda:{target_device}")
    model.eval()
    return ("multimodal", (model, processor))


def _build_engine():
    runtime = args.get("runtime", "simple-transformers")
    if runtime == "vllm":
        return _build_vllm_engine()
    target = device()
    compute_dtype = _select_dtype(target)
    model_kwargs, use_device_map = _build_load_options(target, compute_dtype)
    if args["task"] == "text-generation" and _is_multimodal_config(args["model"]):
        return _build_multimodal_engine(target, model_kwargs, use_device_map)
    pipe_kwargs = {
        "model": args["model"],
        "model_kwargs": model_kwargs,
    }
    if use_device_map:
        pipe_kwargs["device_map"] = "auto"
        model_kwargs.pop("device_map", None)
    else:
        pipe_kwargs["device"] = target
    try:
        return ("transformers", pipeline(PIPELINES[args["task"]], **pipe_kwargs))
    except ValueError:
        if args["task"] == "text-generation":
            if use_device_map:
                model_kwargs["device_map"] = "auto"
            return _build_multimodal_engine(target, model_kwargs, use_device_map)
        raise


def _answer_vllm_step(engine, data, name):
    """True incremental token streaming & live cancellation via vLLM LLMEngine.step()."""
    from vllm import SamplingParams

    prompt = _extract_prompt(data)
    tokens = _max_new_tokens(data)
    temp = float(data.get("temperature", 0.7))
    stream = bool(data.get("stream", False))
    req_id = name[:-5] if name.endswith(".json") else name
    engine.add_request(req_id, prompt, SamplingParams(max_tokens=tokens, temperature=temp))
    emitted = ""
    cancelled = False
    while engine.has_unfinished_requests():
        if _is_cancelled(name):
            try:
                engine.abort_request(req_id)
            except Exception:
                pass
            cancelled = True
            break
        emitted = _drain_vllm_step(engine.step(), req_id, emitted, stream, name)
    if stream:
        _append_chunk(name, [], done=True, error="Client disconnected" if cancelled else None)
    result = {"text": emitted, "runtime": "vllm"}
    if cancelled:
        result["cancelled"] = True
    return result


def _drain_vllm_step(step_outputs, req_id, emitted, stream, name):
    for req_out in step_outputs:
        if getattr(req_out, "request_id", None) != req_id:
            continue
        full_text = req_out.outputs[0].text if req_out.outputs else ""
        delta = full_text[len(emitted) :]
        if delta:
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
    outputs = engine.generate([prompt], SamplingParams(max_tokens=tokens, temperature=temp))
    text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
    if stream:
        _append_chunk(name, [text] if text else [], done=True)
    return {"text": text, "runtime": "vllm"}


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
