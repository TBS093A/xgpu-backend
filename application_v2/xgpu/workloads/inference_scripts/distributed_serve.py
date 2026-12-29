# Multi-node distributed replica for an inference endpoint (Stage 9: Pipeline & Tensor Parallelism).
# Executed by InferenceServer when nodes > 1 as ``python -c "ARGS = {...}; <this file>"``
# (or under torchrun for multi-node Tensor Parallelism with transformers tp_plan="auto").
#
# ARGS:
#   task, runtime, sharding_strategy (pipeline | tensor | hybrid), device, quantization,
#   model, requests, responses, rank, distributed (ShardPlan dict)

import json
import os
import re
import signal
import socket
import struct
import sys
import threading
import time

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

args = ARGS  # noqa: F821 - defined by the backend in front of this script

DEFAULT_NEW_TOKENS = 1024
MAX_NEW_TOKENS = 8192
_STOP_EVENT = threading.Event()
_STOP_FILE = os.environ.get("XGPU_STOP_FILE") or ""
_LAYER_RE = re.compile(r"^(.*?(?:layers|h|blocks))\.(\d+)\.(.*)$")


def _on_stop_signal(_signum, _frame):
    _STOP_EVENT.set()


def _should_stop():
    if _STOP_EVENT.is_set():
        return True
    if _STOP_FILE and os.path.exists(_STOP_FILE):
        _STOP_EVENT.set()
        return True
    return False


for _sig in (signal.SIGTERM, signal.SIGINT):
    try:
        signal.signal(_sig, _on_stop_signal)
    except (ValueError, OSError):
        pass


def _select_device():
    if args["device"] == "CUDA":
        if not torch.cuda.is_available():
            sys.exit("CUDA requested but no GPU is visible on this node")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def _select_dtype(dev):
    if dev.type != "cuda":
        return torch.float32
    major = 0
    if hasattr(torch.cuda, "get_device_capability"):
        try:
            major = torch.cuda.get_device_capability(dev)[0]
        except Exception:
            major = 0
    if major >= 8 and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _dtype_kwarg_name():
    try:
        major = int(str(getattr(transformers, "__version__", "4")).split(".")[0])
    except ValueError:
        major = 4
    return "dtype" if major >= 5 else "torch_dtype"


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


def _format_prompt(tokenizer, data):
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                _messages(data), tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    prompt = str(data.get("prompt") or "")
    if not prompt and isinstance(data.get("messages"), list):
        prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in data["messages"])
    return prompt


def _write_response(name, body):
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
    req_id = name[:-5] if name.endswith(".json") else name
    chunks_path = os.path.join(args["responses"], f"{req_id}.chunks.jsonl")
    record = {"tokens": list(tokens), "done": bool(done)}
    if error is not None:
        record["error"] = str(error)[:1000]
    with open(chunks_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


# ---------------------------------------------------------------------------
# Lightweight length-prefixed binary TCP tensor RPC (Windows + Linux, zero NCCL)
# ---------------------------------------------------------------------------


def _recv_exact(sock, size):
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    while got < size:
        n = sock.recv_into(view[got:], size - got)
        if n == 0:
            raise ConnectionError("peer closed pipeline RPC connection")
        got += n
    return bytes(buf)


def _send_msg(sock, obj):
    meta = {}
    tensors = {}
    for key, val in obj.items():
        if hasattr(val, "detach") and hasattr(val, "cpu"):
            # clone() detaches views (e.g. position_ids = cache_position.unsqueeze(0)) so safetensors never
            # rejects shared underlying storage across keys in the same RPC frame.
            tensors[key] = val.detach().cpu().contiguous().clone()
        else:
            meta[key] = val
    meta_bytes = json.dumps(meta).encode("utf-8")
    if tensors:
        from safetensors.torch import save as st_save

        blob = st_save(tensors)
    else:
        blob = b""
    sock.sendall(struct.pack("!IQ", len(meta_bytes), len(blob)) + meta_bytes + blob)


def _recv_msg(sock):
    header = _recv_exact(sock, 12)
    meta_len, blob_len = struct.unpack("!IQ", header)
    meta = json.loads(_recv_exact(sock, meta_len).decode("utf-8"))
    if blob_len:
        from safetensors.torch import load as st_load

        meta.update(st_load(_recv_exact(sock, blob_len)))
    return meta


def _connect_peer(host, port, timeout_seconds=180.0):
    deadline = time.monotonic() + timeout_seconds
    last_err = None
    while time.monotonic() < deadline and not _should_stop():
        try:
            sock = socket.create_connection((host, int(port)), timeout=15.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(None)
            return sock
        except OSError as exc:
            last_err = exc
            time.sleep(1.0)
    raise RuntimeError(f"Could not connect to pipeline peer {host}:{port}: {last_err}")


# ---------------------------------------------------------------------------
# Stage-selective model loader for Pipeline Parallelism (heterogeneous GPU safe)
# ---------------------------------------------------------------------------


def _partition_layers_local(num_layers, weights):
    n = len(weights)
    total = sum(weights) or 1.0
    norm = [w / total for w in weights]
    exact = [num_layers * w for w in norm]
    counts = [max(1, int(x)) for x in exact] if num_layers >= n else [1 if i < num_layers else 0 for i in range(n)]
    diff = num_layers - sum(counts)
    if diff > 0:
        for i in sorted(range(n), key=lambda idx: (-(exact[idx] - int(exact[idx])), idx))[:diff]:
            counts[i] += 1
    while diff < 0:
        reducible = [i for i in range(n) if counts[i] > 1]
        if not reducible:
            break
        victim = max(reducible, key=lambda idx: (counts[idx] - exact[idx], counts[idx], -idx))
        counts[victim] -= 1
        diff += 1
    ranges, cur = [], 0
    for c in counts:
        ranges.append((cur, cur + c))
        cur += c
    return ranges


def _find_decoder_parts(model):
    """Locate (layers_list, embed_tokens, norm, rotary_emb, lm_head) universally across HF models."""
    lm_head = getattr(model, "lm_head", None)
    inner = getattr(model, "model", None) or getattr(model, "transformer", None)
    if inner is not None and hasattr(inner, "language_model"):
        inner = inner.language_model
    if inner is None:
        raise RuntimeError(f"Unsupported model structure for pipeline sharding: {type(model).__name__}")
    layers = getattr(inner, "layers", None) or getattr(inner, "h", None) or getattr(inner, "blocks", None)
    if layers is None:
        raise RuntimeError(f"Could not locate decoder layers on {type(inner).__name__}")
    embed = getattr(inner, "embed_tokens", None) or getattr(inner, "wte", None)
    norm = getattr(inner, "norm", None) or getattr(inner, "ln_f", None)
    rotary = getattr(inner, "rotary_emb", None)
    return inner, layers, embed, norm, rotary, lm_head


def _collect_safetensor_paths(model_dir):
    paths = []
    for name in sorted(os.listdir(model_dir)):
        if name.endswith(".safetensors"):
            paths.append(os.path.join(model_dir, name))
    return paths


def _is_key_for_stage(key, rank, world_size, layer_start, layer_end):
    match = _LAYER_RE.match(key)
    if match:
        idx = int(match.group(2))
        return layer_start <= idx < layer_end
    low = key.lower()
    if rank == 0 and ("embed_tokens." in low or "wte." in low or "rotary" in low):
        return True
    if rank == world_size - 1 and (
        "lm_head." in low
        or low.endswith((".norm.weight", ".norm.bias", "ln_f.weight", "ln_f.bias"))
        or "embed_tokens." in low
    ):
        return True
    return False


def _emit_progress(pct, stage=None):
    val = max(0.0, min(100.0, float(pct)))
    if stage:
        print(f"XGPU_STAGE:{stage}", flush=True)
    print(f"XGPU_PROGRESS:{val:.1f}", flush=True)


def _load_stage_tensors(model_dir, rank, world_size, layer_start, layer_end):
    from safetensors import safe_open

    paths = _collect_safetensor_paths(model_dir)
    stage_keys = []
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as handle:
            wanted = [k for k in handle.keys() if _is_key_for_stage(k, rank, world_size, layer_start, layer_end)]
            if wanted:
                stage_keys.append((path, wanted))

    total = sum(len(wanted) for _, wanted in stage_keys) or 1
    loaded = 0
    last_pct = 15.0
    tensors = {}
    for path, wanted in stage_keys:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in wanted:
                tensors[key] = handle.get_tensor(key)
                loaded += 1
                pct = 15.0 + 40.0 * (loaded / total)
                if pct - last_pct >= 6.0 or loaded == total:
                    last_pct = pct
                    _emit_progress(pct, f"Reading stage tensors ({loaded}/{total})")
    return tensors


def _strip_key_prefix(tensors, inner_prefix):
    """Map full checkpoint keys to submodule keys cleanly."""
    mapped = {}
    for key, val in tensors.items():
        mapped[key] = val
        if inner_prefix and key.startswith(inner_prefix):
            mapped[key[len(inner_prefix) :]] = val
    return mapped


def _load_module_weights(module, state_dict, prefix_candidates, dev, dtype):
    matched = {}
    target_keys = set(module.state_dict().keys())
    for cand in prefix_candidates:
        for k in target_keys:
            full = f"{cand}{k}" if cand else k
            if full in state_dict:
                matched[k] = state_dict[full].to(device=dev, dtype=dtype)
        if len(matched) == len(target_keys):
            break
    missing = target_keys - set(matched.keys())
    if missing:
        raise RuntimeError(f"Missing stage tensors for {prefix_candidates}: {sorted(missing)[:5]}")
    module.to_empty(device=dev)
    module.load_state_dict(matched, strict=True, assign=True)
    module.to(device=dev, dtype=dtype)
    module.eval()


def _detect_layer_prefix(state_dict, layer_idx):
    needle = f".{layer_idx}."
    for key in state_dict:
        m = _LAYER_RE.match(key)
        if m and int(m.group(2)) == layer_idx:
            return f"{m.group(1)}.{layer_idx}."
    for key in state_dict:
        if needle in key:
            return key.split(needle, 1)[0] + needle
    return f"model.layers.{layer_idx}."


def _init_rotary_on_device(rotary, cfg, dev):
    if rotary is None:
        return None
    rotary.to_empty(device=dev)
    if hasattr(rotary, "inv_freq"):
        try:
            text_cfg = getattr(cfg, "text_config", cfg)
            return type(rotary)(config=text_cfg, device=dev)
        except Exception:
            return rotary.to(dev)
    return rotary


def _load_stage_io_modules(rank, world_size, embed, norm, lm_head, tensors, tie_embeddings, dev, dtype):
    stage_embed = None
    if rank == 0 and embed is not None:
        _load_module_weights(
            embed,
            tensors,
            ["model.embed_tokens.", "model.language_model.embed_tokens.", "transformer.wte."],
            dev,
            dtype,
        )
        stage_embed = embed
    stage_norm = None
    stage_lm_head = None
    if rank == world_size - 1:
        if norm is not None:
            _load_module_weights(
                norm,
                tensors,
                ["model.norm.", "model.language_model.norm.", "transformer.ln_f."],
                dev,
                dtype,
            )
            stage_norm = norm
        if lm_head is not None:
            cands = ["lm_head."]
            if tie_embeddings:
                cands += ["model.embed_tokens.", "model.language_model.embed_tokens.", "transformer.wte."]
            _load_module_weights(lm_head, tensors, cands, dev, dtype)
            stage_lm_head = lm_head
    return stage_embed, stage_norm, stage_lm_head


def _build_pipeline_stage(model_dir, rank, world_size, layer_start, layer_end, dev, dtype):
    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    tie_embeddings = bool(
        getattr(cfg, "tie_word_embeddings", False)
        or getattr(getattr(cfg, "text_config", None), "tie_word_embeddings", False)
    )
    has_media = bool(getattr(cfg, "vision_config", None) or getattr(cfg, "audio_config", None))
    model_cls = AutoModelForImageTextToText if has_media else AutoModelForCausalLM

    with init_empty_weights():
        skeleton = model_cls.from_config(cfg)
    _inner, all_layers, embed, norm, rotary, lm_head = _find_decoder_parts(skeleton)
    if layer_start is None or layer_end is None:
        shares = [float(s.get("share_pct", 1.0 / world_size)) for s in args["distributed"]["shards"]]
        layer_start, layer_end = _partition_layers_local(len(all_layers), shares)[rank]

    _emit_progress(12, f"Preparing layers [{layer_start},{layer_end})/{len(all_layers)}")
    tensors = _load_stage_tensors(model_dir, rank, world_size, layer_start, layer_end)
    stage_layers = torch.nn.ModuleList()
    stage_count = max(1, layer_end - layer_start)
    last_layer_pct = 55.0
    for idx, global_idx in enumerate(range(layer_start, layer_end)):
        layer = all_layers[global_idx]
        _load_module_weights(layer, tensors, [_detect_layer_prefix(tensors, global_idx)], dev, dtype)
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = global_idx - layer_start
        stage_layers.append(layer)
        pct = 55.0 + 33.0 * ((idx + 1) / stage_count)
        if pct - last_layer_pct >= 6.0 or idx + 1 == stage_count:
            last_layer_pct = pct
            _emit_progress(pct, f"Loading GPU layers ({idx + 1}/{stage_count})")

    rotary = _init_rotary_on_device(rotary, cfg, dev)
    stage_embed, stage_norm, stage_lm_head = _load_stage_io_modules(
        rank, world_size, embed, norm, lm_head, tensors, tie_embeddings, dev, dtype
    )
    _emit_progress(92, f"Stage layers [{layer_start},{layer_end})/{len(all_layers)} on GPU")
    alloc_gib = (torch.cuda.memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    print(
        f"Pipeline stage rank={rank}/{world_size} loaded layers=[{layer_start},{layer_end})/{len(all_layers)} "
        f"dtype={dtype} cuda_alloc={alloc_gib:.2f}GiB",
        flush=True,
    )
    return {
        "rank": rank,
        "world_size": world_size,
        "layer_start": layer_start,
        "layer_end": layer_end,
        "total_layers": len(all_layers),
        "layers": stage_layers,
        "embed": stage_embed,
        "norm": stage_norm,
        "rotary": rotary,
        "lm_head": stage_lm_head,
        "device": dev,
        "dtype": dtype,
        "caches": {},
    }


def _sample_next_token(logits, temperature, top_p):
    row = logits[0, -1, :].float()
    if temperature is None or float(temperature) <= 0.0:
        return int(torch.argmax(row).item())
    scaled = row / max(1e-5, float(temperature))
    probs = torch.softmax(scaled, dim=-1)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = cdf - sorted_probs > float(top_p)
        sorted_probs[mask] = 0.0
        sorted_probs /= sorted_probs.sum().clamp_min(1e-9)
        pick = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, num_samples=1).item())


def _build_causal_mask(seq_len, cache_len, dtype, dev):
    if seq_len <= 1:
        return None
    total_len = cache_len + seq_len
    mask = torch.full((seq_len, total_len), float("-inf"), dtype=dtype, device=dev)
    mask = torch.triu(mask, diagonal=1 + cache_len)
    return mask.unsqueeze(0).unsqueeze(0)


def _run_stage_layers(stage, hidden_states, position_ids, cache_position, req_id):
    from transformers.cache_utils import DynamicCache

    dev = stage["device"]
    dtype = stage["dtype"]
    hidden_states = hidden_states.to(device=dev, dtype=dtype)
    position_ids = position_ids.to(device=dev)
    cache_position = cache_position.to(device=dev)

    kv_cache = stage["caches"].get(req_id)
    if kv_cache is None:
        kv_cache = DynamicCache()
        stage["caches"][req_id] = kv_cache
    prev_len = int(cache_position[0].item())
    causal_mask = _build_causal_mask(hidden_states.shape[1], prev_len, dtype, dev)

    pos_emb = None
    if stage["rotary"] is not None:
        pos_emb = stage["rotary"](hidden_states, position_ids)

    with torch.inference_mode():
        for layer in stage["layers"]:
            call_kwargs = {
                "attention_mask": causal_mask,
                "position_ids": position_ids,
                "past_key_values": kv_cache,
                "use_cache": True,
                "cache_position": cache_position,
            }
            if pos_emb is not None:
                call_kwargs["position_embeddings"] = pos_emb
            out = layer(hidden_states, **call_kwargs)
            hidden_states = out[0] if isinstance(out, tuple) else out
    return hidden_states


def _finish_last_stage(stage, hidden_states, temperature, top_p):
    with torch.inference_mode():
        tail = hidden_states[:, -1:, :]
        if stage["norm"] is not None:
            tail = stage["norm"](tail)
        logits = stage["lm_head"](tail)
    return _sample_next_token(logits, temperature, top_p)


def _accept_upstream(listen_port, stage):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", int(listen_port)))
    srv.listen(2)
    srv.settimeout(1.0)
    print(f"Ready (pipeline-worker rank={stage['rank']}/{stage['world_size']} port={listen_port})", flush=True)
    while not _should_stop():
        try:
            conn, _addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return srv, conn
        except socket.timeout:
            continue
    return srv, None


def _handle_worker_step(stage, msg, next_sock):
    hidden = _run_stage_layers(
        stage, msg["hidden"], msg["position_ids"], msg["cache_position"], msg["req_id"]
    )
    if next_sock is None:
        tok_id = _finish_last_stage(stage, hidden, msg.get("temperature"), msg.get("top_p"))
        return {"op": "token", "token_id": tok_id}
    _send_msg(
        next_sock,
        {
            "op": "step",
            "req_id": msg["req_id"],
            "hidden": hidden.to(device="cpu", dtype=torch.float16),
            "position_ids": msg["position_ids"],
            "cache_position": msg["cache_position"],
            "temperature": msg.get("temperature"),
            "top_p": msg.get("top_p"),
        },
    )
    return _recv_msg(next_sock)


def _handle_worker_msg(stage, msg, next_sock):
    op = msg.get("op")
    if op == "step":
        return False, _handle_worker_step(stage, msg, next_sock)
    if op == "ping":
        if next_sock is not None:
            _send_msg(next_sock, msg)
            reply = _recv_msg(next_sock)
        else:
            reply = {"op": "pong", "ranks": []}
        reply["ranks"].append(stage["rank"])
        return False, reply
    if op == "end":
        stage["caches"].pop(msg["req_id"], None)
        if next_sock is not None:
            _send_msg(next_sock, msg)
            _recv_msg(next_sock)
        return False, {"op": "ok"}
    if op == "shutdown":
        if next_sock is not None:
            _send_msg(next_sock, msg)
        return True, {"op": "bye"}
    return False, {"op": "error", "error": f"unknown op {op!r}"}


def _close_quietly(*socks):
    for s in socks:
        if s is not None:
            try:
                s.close()
            except OSError:
                pass


def _pipeline_worker_loop(stage, listen_port, next_peer):
    next_sock = _connect_peer(next_peer["address"], next_peer["port"]) if next_peer else None
    srv, conn = _accept_upstream(listen_port, stage)
    if conn is None:
        _close_quietly(next_sock, srv)
        return
    try:
        while not _should_stop():
            stop_now, reply = _handle_worker_msg(stage, _recv_msg(conn), next_sock)
            _send_msg(conn, reply)
            if stop_now:
                break
    finally:
        _close_quietly(conn, next_sock, srv)


def _eos_token_ids(tokenizer):
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return set()
    return {int(x) for x in eos} if isinstance(eos, list) else {int(eos)}


def _pipeline_step_once(stage, next_sock, req_id, input_ids, pos_cursor, temperature, top_p):
    seq_len = input_ids.shape[1]
    cache_pos = torch.arange(pos_cursor, pos_cursor + seq_len, dtype=torch.long)
    pos_ids = cache_pos.unsqueeze(0)
    with torch.inference_mode():
        hidden = stage["embed"](input_ids)
    hidden = _run_stage_layers(stage, hidden, pos_ids, cache_pos, req_id)
    _send_msg(
        next_sock,
        {
            "op": "step",
            "req_id": req_id,
            "hidden": hidden.to(device="cpu", dtype=torch.float16),
            "position_ids": pos_ids,
            "cache_position": cache_pos,
            "temperature": temperature,
            "top_p": top_p,
        },
    )
    return int(_recv_msg(next_sock)["token_id"]), pos_cursor + seq_len


def _count_tokens(tokenizer, text):
    text = str(text or "")
    if not text:
        return 0
    if tokenizer is not None:
        try:
            return int(len(tokenizer.encode(text, add_special_tokens=False)))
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

    return {
        "usage": {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        },
        "timings": {
            "ttft_ms": ttft_ms,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "total_ms": round(total_ms, 2),
            "tokens_per_second": tok_s,
            "decode_tokens_per_second": decode_tok_s,
            "inter_token_latency_ms": itl_ms,
            "peak_vram_mb": peak_vram_mb,
        },
    }


def _pipeline_generate(stage, tokenizer, next_sock, data, name):
    req_id = name[:-5] if name.endswith(".json") else name
    enc = tokenizer(_format_prompt(tokenizer, data), return_tensors="pt")
    input_ids = enc["input_ids"].to(stage["device"])
    prompt_tokens = int(input_ids.shape[-1])
    eos_ids = _eos_token_ids(tokenizer)
    stream = bool(data.get("stream", False))
    generated_ids, emitted_text, cancelled, pos_cursor = [], "", False, 0
    started_at = time.perf_counter()
    first_token_at = None
    try:
        for _ in range(_max_new_tokens(data)):
            if _is_cancelled(name):
                cancelled = True
                break
            next_tok, pos_cursor = _pipeline_step_once(
                stage, next_sock, req_id, input_ids, pos_cursor, data.get("temperature"), data.get("top_p")
            )
            if first_token_at is None:
                first_token_at = time.perf_counter()
            if next_tok in eos_ids:
                break
            generated_ids.append(next_tok)
            input_ids = torch.tensor([[next_tok]], dtype=torch.long, device=stage["device"])
            if stream:
                decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
                delta = decoded[len(emitted_text) :]
                if delta:
                    emitted_text = decoded
                    _append_chunk(name, [delta], done=False)
    finally:
        stage["caches"].pop(req_id, None)
        try:
            _send_msg(next_sock, {"op": "end", "req_id": req_id})
            _recv_msg(next_sock)
        except Exception:
            pass

    finished_at = time.perf_counter()
    final_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    if stream:
        rem = final_text[len(emitted_text) :]
        _append_chunk(name, [rem] if rem else [], done=True, error="Client disconnected" if cancelled else None)
    out = {
        "text": final_text,
        "sharding_strategy": "pipeline",
        "world_size": stage["world_size"],
        **_build_generation_metrics(
            prompt_tokens, len(generated_ids), started_at, first_token_at, finished_at, _peak_vram_mb()
        ),
    }
    if cancelled:
        out["cancelled"] = True
    return out


def _run_pipeline_gang(dist_cfg, rank, dev, dtype):
    shards = dist_cfg["shards"]
    my_shard = next(s for s in shards if s["rank"] == rank)
    world_size = int(dist_cfg["world_size"])
    stage = _build_pipeline_stage(
        args["model"],
        rank,
        world_size,
        my_shard.get("layer_start"),
        my_shard.get("layer_end"),
        dev,
        dtype,
    )
    next_peer = next((s for s in shards if s["rank"] == rank + 1), None)
    if rank > 0:
        _emit_progress(100, "Ready (pipeline worker)")
        _pipeline_worker_loop(stage, my_shard["port"], next_peer)
        return

    _emit_progress(95, "Connecting to pipeline peers")
    tokenizer = AutoTokenizer.from_pretrained(args["model"], local_files_only=True)
    next_sock = _connect_peer(next_peer["address"], next_peer["port"])
    _send_msg(next_sock, {"op": "ping"})
    pong = _recv_msg(next_sock)
    print(f"Pipeline gang handshake OK: peers={sorted(pong.get('ranks', []))}", flush=True)

    os.makedirs(args["requests"], exist_ok=True)
    os.makedirs(args["responses"], exist_ok=True)
    _emit_progress(100, "Ready")
    print(f"Ready (pipeline-head world={world_size})", flush=True)
    try:
        while not _should_stop():
            names = sorted(
                n for n in os.listdir(args["requests"]) if n.endswith(".json") and not n.startswith(".")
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
                    body = {"output": _pipeline_generate(stage, tokenizer, next_sock, payload, name)}
                except Exception as exc:
                    body = {"error": f"{type(exc).__name__}: {exc}"[:1000]}
                _write_response(name, body)
                for stale in (path, _cancel_path(name)):
                    try:
                        os.remove(stale)
                    except FileNotFoundError:
                        pass
    finally:
        try:
            _send_msg(next_sock, {"op": "shutdown"})
            _recv_msg(next_sock)
            next_sock.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Multi-node Tensor Parallelism via transformers 5.5 native tp_plan="auto"
# ---------------------------------------------------------------------------


def _tp_next_packet(rank):
    if rank != 0:
        return [None]
    if _should_stop():
        return [{"op": "shutdown"}]
    names = sorted(n for n in os.listdir(args["requests"]) if n.endswith(".json") and not n.startswith("."))
    if not names:
        time.sleep(0.05)
        return [{"op": "idle"}]
    path = os.path.join(args["requests"], names[0])
    with open(path, encoding="utf-8") as handle:
        return [{"op": "req", "name": names[0], "path": path, "payload": json.load(handle)}]


def _tp_generate_one(model, tokenizer, dev, payload, name, rank, world_size):
    from transformers import TextIteratorStreamer

    inputs = tokenizer(_format_prompt(tokenizer, payload), return_tensors="pt").to(dev)
    prompt_tokens = int(inputs["input_ids"].shape[-1])
    gen_kwargs = {"max_new_tokens": _max_new_tokens(payload)}
    temp = payload.get("temperature")
    if temp is not None and float(temp) > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temp)
    else:
        gen_kwargs["do_sample"] = False

    started_at = time.perf_counter()
    first_token_at = None
    if rank == 0 and payload.get("stream"):
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        parts = []

        def _stream_generate():
            with torch.no_grad():
                model.generate(**inputs, **gen_kwargs, streamer=streamer)

        thread = threading.Thread(target=_stream_generate, daemon=True)
        thread.start()
        for piece in streamer:
            if piece:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                parts.append(piece)
                _append_chunk(name, [piece], done=False)
        thread.join()
        finished_at = time.perf_counter()
        _append_chunk(name, [], done=True)
        text = "".join(parts)
        completion_tokens = _count_tokens(tokenizer, text)
    else:
        # Use torch.no_grad() (not inference_mode) so PyTorch DTensor/TP in-place collectives succeed.
        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        finished_at = time.perf_counter()
        completion_tokens = max(0, int(out_ids.shape[-1]) - prompt_tokens)
        text = tokenizer.decode(out_ids[0][prompt_tokens:], skip_special_tokens=True)
    return {
        "text": text,
        "sharding_strategy": "tensor",
        "world_size": world_size,
        **_build_generation_metrics(
            prompt_tokens, completion_tokens, started_at, first_token_at, finished_at, _peak_vram_mb()
        ),
    }


def _init_tp_device_and_backend(dist_cfg, dev):
    import torch.distributed as dist

    if dev.type == "cuda":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if local_rank < torch.cuda.device_count():
            torch.cuda.set_device(local_rank)
            dev = torch.device(f"cuda:{local_rank}")
    nccl_ok = dev.type == "cuda" and dist.is_nccl_available() and dist_cfg.get("interconnect") != "tcp"
    return dev, ("nccl" if nccl_ok else "gloo")


def _patch_gloo_device_mesh(backend):
    """Rewrite PyTorch DeviceMesh's hardcoded ``cuda:nccl`` backend to ``gloo`` when NCCL is unavailable."""
    if backend != "gloo":
        return
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as _c10d

    try:
        import torch.distributed.device_mesh as _dm
    except Exception:
        _dm = None

    orig_new_group = _c10d.new_group

    def _gloo_new_group(*a, **kw):
        b = kw.get("backend")
        if isinstance(b, str) and "nccl" in b.lower():
            kw["backend"] = "gloo"
        elif len(a) >= 3 and isinstance(a[2], str) and "nccl" in a[2].lower():
            a = (*a[:2], "gloo", *a[3:])
        return orig_new_group(*a, **kw)

    dist.new_group = _gloo_new_group
    _c10d.new_group = _gloo_new_group
    if _dm is not None and hasattr(_dm, "new_group"):
        _dm.new_group = _gloo_new_group


def _negotiate_tp_dtype(dist, local_dtype, world_size):
    """Negotiate one lowest-common-denominator dtype across all TP ranks before loading weights.

    Prevents silent numeric corruption on heterogeneous gangs (e.g. bf16 Ampere + fp16 Maxwell/Turing)
    where all_reduce would otherwise sum raw bf16 and fp16 bit patterns together.
    """
    label = "bf16" if local_dtype == torch.bfloat16 else ("fp16" if local_dtype == torch.float16 else "fp32")
    gathered = [None] * world_size
    dist.all_gather_object(gathered, label)
    if "fp32" in gathered:
        return torch.float32
    if "fp16" in gathered:
        return torch.float16
    return torch.bfloat16


def _run_tensor_parallel_gang(dist_cfg, dev, dtype):
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM

    dev, backend = _init_tp_device_and_backend(dist_cfg, dev)
    _patch_gloo_device_mesh(backend)
    _emit_progress(10, f"Initializing torch.distributed ({backend})")
    dist.init_process_group(backend=backend)
    rank, world_size = dist.get_rank(), dist.get_world_size()
    dtype = _negotiate_tp_dtype(dist, dtype, world_size)
    if rank == 0:
        print(f"Tensor-parallel consensus dtype={dtype} world_size={world_size} backend={backend}", flush=True)

    _emit_progress(20, "Loading tensor-parallel weights")
    tokenizer = AutoTokenizer.from_pretrained(args["model"], local_files_only=True)
    load_kwargs = {"local_files_only": True, _dtype_kwarg_name(): dtype, "tp_plan": "auto"}
    model = AutoModelForCausalLM.from_pretrained(args["model"], **load_kwargs)
    model.eval()
    _emit_progress(100, "Ready")
    if rank == 0:
        os.makedirs(args["requests"], exist_ok=True)
        os.makedirs(args["responses"], exist_ok=True)
        print(f"Ready (tensor-parallel world={world_size} backend={backend})", flush=True)

    try:
        while True:
            packet = _tp_next_packet(rank)
            dist.broadcast_object_list(packet, src=0)
            msg = packet[0]
            if msg["op"] == "shutdown":
                break
            if msg["op"] == "idle":
                continue
            try:
                body = {"output": _tp_generate_one(model, tokenizer, dev, msg["payload"], msg["name"], rank, world_size)}
            except Exception as exc:
                body = {"error": f"{type(exc).__name__}: {exc}"[:1000]}
            if rank == 0:
                _write_response(msg["name"], body)
                for stale in (msg["path"], _cancel_path(msg["name"])):
                    try:
                        os.remove(stale)
                    except FileNotFoundError:
                        pass
    finally:
        dist.destroy_process_group()


def main():
    _emit_progress(5, "Starting distributed serving runtime")
    dist_cfg = args["distributed"]
    rank = int(args.get("rank", os.environ.get("XGPU_NODE_RANK", "0")))
    dev = _select_device()
    dtype = _select_dtype(dev)
    strategy = dist_cfg["strategy"]
    if strategy == "pipeline":
        _run_pipeline_gang(dist_cfg, rank, dev, dtype)
    elif strategy == "tensor":
        _run_tensor_parallel_gang(dist_cfg, dev, dtype)
    else:
        sys.exit(f"Unsupported distributed strategy {strategy!r} for simple-transformers runtime")
    print("Shutting down cleanly", flush=True)


if __name__ == "__main__":
    main()
