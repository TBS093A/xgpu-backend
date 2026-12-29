# High-speed llama.cpp (llama-server) replica for the inference-server workload.
# Pure Python stdlib supervisor: zero PyTorch/transformers import overhead (<0.5s startup),
# spawns native CUDA `llama-server` with FlashAttention + quantized KV cache + continuous batching
# (`-np <slots>`) and dispatches concurrent requests via ThreadPoolExecutor.

import concurrent.futures
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.request

args = ARGS  # noqa: F821 - defined by the backend in front of this script

DEFAULT_NEW_TOKENS = 1024
MAX_NEW_TOKENS = 8192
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


def _emit_progress(pct, stage=None):
    val = max(0.0, min(100.0, float(pct)))
    if stage:
        print(f"XGPU_STAGE:{stage}", flush=True)
    print(f"XGPU_PROGRESS:{val:.1f}", flush=True)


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


def write(name, body):
    partial = os.path.join(args["responses"], f".{name}.tmp")
    with open(partial, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    os.replace(partial, os.path.join(args["responses"], name))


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


def _peak_vram_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        vals = [int(line.strip()) for line in out.splitlines() if line.strip().isdigit()]
        if vals:
            return max(vals)
    except Exception:
        pass
    return None


def _build_generation_metrics(prompt_tokens, completion_tokens, started_at, first_token_at, finished_at, peak_vram_mb=None):
    p_tok = max(0, int(prompt_tokens or 0))
    c_tok = max(0, int(completion_tokens or 0))
    total_s = max(1e-4, float(finished_at) - float(started_at))
    total_ms = total_s * 1000.0
    tok_s = round(c_tok / total_s, 2) if c_tok > 0 else 0.0
    ttft_ms = prefill_ms = decode_ms = None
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
    return {
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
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


def _find_llama_server():
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    for candidate in (os.environ.get("XGPU_LLAMA_SERVER_BIN"), shutil.which("llama-server"), shutil.which(exe)):
        if candidate and os.path.isfile(candidate):
            return candidate
    roots = [
        os.environ.get("XGPU_TOOLS_DIR"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "xgpu", "tools"),
        os.path.expanduser("~/.local/share/xgpu/tools"),
    ]
    for root in roots:
        base = os.path.join(root, "llama-cpp") if root else ""
        if not base or not os.path.isdir(base):
            continue
        for dirpath, _dirs, files in os.walk(base):
            if exe in files:
                return os.path.join(dirpath, exe)
    raise RuntimeError(
        "llama-server binary not found on this node; run 'Install Tools -> llama-cpp' on the node first."
    )


def _is_primary_gguf(path):
    low = os.path.basename(path).lower()
    return not (re.search(r"-(\d{5})-of-\d{5}\.gguf$", low) and "-00001-of-" not in low)


def _rank_gguf(path):
    low = os.path.basename(path).lower()
    priority = ("q4_k_m", "q5_k_m", "q4_k_s", "q6_k", "q8_0", "q4_0")
    for idx, tag in enumerate(priority):
        if tag in low:
            return (idx, len(low), low)
    return (len(priority), len(low), low)


def _select_gguf_model(model_dir, preferred=None):
    all_gguf = [
        os.path.join(root, fname)
        for root, _dirs, files in os.walk(model_dir)
        for fname in sorted(files)
        if fname.lower().endswith(".gguf")
    ]
    if not all_gguf:
        raise RuntimeError(f"No .gguf file found in {model_dir}; pull a GGUF model repository for llama-cpp.")
    if preferred:
        want = str(preferred).strip().lower()
        for path in all_gguf:
            if os.path.basename(path).lower() == want or path.lower().endswith(want):
                return path
    non_proj = [p for p in all_gguf if "mmproj" not in os.path.basename(p).lower()] or all_gguf
    primaries = [p for p in non_proj if _is_primary_gguf(p)] or non_proj
    return min(primaries, key=_rank_gguf)


def _free_local_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _spawn_llama_server(bin_path, gguf_path, port, slots, total_ctx, kv_q, flash_attn, draft_gguf=None):
    ngl = "999" if args.get("device", "CUDA") == "CUDA" else "0"
    cmd = [
        bin_path,
        "-m", gguf_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", ngl,
        "-np", str(slots),
        "-c", str(total_ctx),
        "-ctk", kv_q,
        "-ctv", kv_q,
        "-fa", flash_attn,
        "--metrics",
    ]
    if draft_gguf:
        cmd.extend([
            "-md", draft_gguf,
            "-ngld", ngl,
            "--spec-draft-n-max", str(max(1, min(int(args.get("draft_max") or 8), 32))),
            "--spec-draft-p-min", str(float(args.get("draft_p_min") or 0.75)),
        ])
    if args.get("task") == "embeddings":
        cmd.append("--embedding")
    env = dict(os.environ)
    bin_dir = os.path.dirname(os.path.abspath(bin_path))
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = bin_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    print(f"Starting llama-server: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)

    def _echo():
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"[llama-server] {line.rstrip()}", flush=True)

    threading.Thread(target=_echo, daemon=True).start()
    return proc


def _wait_llama_health(proc, url, timeout_s=300.0):
    deadline = time.monotonic() + timeout_s
    pct = 25.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        pct = min(92.0, pct + 3.0)
        _emit_progress(pct, "Loading GGUF into GPU VRAM")
        time.sleep(0.35)
    return False


def _merge_llama_timings(llama_timings, base_metrics):
    if not isinstance(llama_timings, dict):
        return base_metrics
    t = dict(base_metrics["timings"])
    u = dict(base_metrics["usage"])
    if llama_timings.get("prompt_n") is not None and not u.get("prompt_tokens"):
        u["prompt_tokens"] = int(llama_timings["prompt_n"])
    if llama_timings.get("predicted_n") is not None and not u.get("completion_tokens"):
        u["completion_tokens"] = int(llama_timings["predicted_n"])
    u["total_tokens"] = u["prompt_tokens"] + u["completion_tokens"]
    if llama_timings.get("prompt_ms") is not None:
        t["prefill_ms"] = round(float(llama_timings["prompt_ms"]), 2)
        if t["ttft_ms"] is None:
            t["ttft_ms"] = t["prefill_ms"]
    if llama_timings.get("predicted_ms") is not None:
        t["decode_ms"] = round(float(llama_timings["predicted_ms"]), 2)
    if llama_timings.get("predicted_per_second") is not None:
        t["decode_tokens_per_second"] = round(float(llama_timings["predicted_per_second"]), 2)
    if llama_timings.get("predicted_per_token_ms") is not None:
        t["inter_token_latency_ms"] = round(float(llama_timings["predicted_per_token_ms"]), 2)
    return {"usage": u, "timings": t}


def _answer_llama_sync(req, started_at):
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
    finished_at = time.perf_counter()
    text = ((parsed.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    usage = parsed.get("usage") or {}
    metrics = _merge_llama_timings(
        parsed.get("timings"),
        _build_generation_metrics(
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            started_at,
            None,
            finished_at,
            _peak_vram_mb(),
        ),
    )
    return {"text": text, "runtime": "llama-cpp", **metrics}


def _parse_sse_chunk(raw_line):
    line = raw_line.decode("utf-8", errors="replace").strip()
    if not line.startswith("data:"):
        return None, False
    chunk_str = line[5:].strip()
    if chunk_str == "[DONE]":
        return None, True
    try:
        return json.loads(chunk_str), False
    except Exception:
        return None, False


def _answer_llama_stream(req, name, started_at):
    parts, first_token_at, cancelled, usage, llama_timings = [], None, False, {}, None
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw_line in resp:
            if _is_cancelled(name):
                cancelled = True
                break
            obj, is_done = _parse_sse_chunk(raw_line)
            if is_done:
                break
            if not isinstance(obj, dict):
                continue
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            if isinstance(obj.get("timings"), dict):
                llama_timings = obj["timings"]
            delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content")
            if delta:
                first_token_at = first_token_at or time.perf_counter()
                parts.append(delta)
                _append_chunk(name, [delta], done=False)
    finished_at = time.perf_counter()
    text = "".join(parts)
    metrics = _merge_llama_timings(
        llama_timings,
        _build_generation_metrics(
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens") or len(text.split()),
            started_at,
            first_token_at,
            finished_at,
            _peak_vram_mb(),
        ),
    )
    _append_chunk(name, [], done=True, error="Client disconnected" if cancelled else None)
    out = {"text": text, "runtime": "llama-cpp", **metrics}
    if cancelled:
        out["cancelled"] = True
    return out


def _answer_llama_cpp(engine, data, name):
    url = engine["url"]
    if args["task"] == "embeddings":
        body = json.dumps({"input": str(data.get("text") or "")}).encode("utf-8")
        req = urllib.request.Request(f"{url}/v1/embeddings", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        return {"embedding": parsed["data"][0]["embedding"], "runtime": "llama-cpp"}

    stream = bool(data.get("stream", False))
    payload = {
        "messages": _messages(data),
        "max_tokens": _max_new_tokens(data),
        "temperature": float(data.get("temperature", 0.7)),
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if data.get("top_p") is not None:
        payload["top_p"] = float(data["top_p"])
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started_at = time.perf_counter()
    return _answer_llama_stream(req, name, started_at) if stream else _answer_llama_sync(req, started_at)


def _start_engine():
    _emit_progress(5, "Initializing llama-cpp runtime")
    bin_path = _find_llama_server()
    gguf_path = _select_gguf_model(args["model"], args.get("gguf_file"))
    draft_dir = args.get("draft_model")
    draft_gguf = _select_gguf_model(draft_dir) if draft_dir and os.path.isdir(draft_dir) else None
    slots = max(1, min(int(args.get("parallel_slots") or 4), 32))
    ctx_per_slot = max(512, int(args.get("context_length") or 4096))
    total_ctx = min(ctx_per_slot * slots, 131072)
    kv_q = str(args.get("kv_cache_quant") or "q8_0")
    port = _free_local_port()
    url = f"http://127.0.0.1:{port}"
    spec_tag = f" + draft={os.path.basename(draft_gguf)}" if draft_gguf else ""
    _emit_progress(15, f"Starting llama-server ({os.path.basename(gguf_path)}{spec_tag}, slots={slots})")
    proc = _spawn_llama_server(bin_path, gguf_path, port, slots, total_ctx, kv_q, "on", draft_gguf=draft_gguf)
    if not _wait_llama_health(proc, url):
        if proc.poll() is None:
            proc.terminate()
        if kv_q != "f16":
            print("Retrying llama-server with flash-attn=off & f16 KV cache (legacy GPU fallback)", flush=True)
            port = _free_local_port()
            url = f"http://127.0.0.1:{port}"
            proc = _spawn_llama_server(bin_path, gguf_path, port, slots, total_ctx, "f16", "off", draft_gguf=draft_gguf)
            if not _wait_llama_health(proc, url):
                raise RuntimeError("llama-server failed to become healthy")
        else:
            raise RuntimeError("llama-server failed to become healthy")
    _emit_progress(96, "llama-server ready")
    return {"proc": proc, "url": url, "slots": slots}


def _process_file(engine, name):
    path = os.path.join(args["requests"], name)
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        body = {"output": _answer_llama_cpp(engine, payload, name)}
    except Exception as exc:
        body = {"error": f"{type(exc).__name__}: {exc}"[:1000]}
    write(name, body)
    for stale in (path, _cancel_path(name)):
        try:
            os.remove(stale)
        except FileNotFoundError:
            pass


for _sig in (signal.SIGTERM, signal.SIGINT):
    try:
        signal.signal(_sig, _on_stop_signal)
    except (ValueError, OSError):
        pass

engine = _start_engine()
os.makedirs(args["requests"], exist_ok=True)
os.makedirs(args["responses"], exist_ok=True)
_emit_progress(100, "Ready")
print(f"Ready (llama-cpp, slots={engine['slots']})", flush=True)

in_flight = set()
lock = threading.Lock()
executor = concurrent.futures.ThreadPoolExecutor(max_workers=engine["slots"])
try:
    while not _should_stop():
        if engine["proc"].poll() is not None:
            raise RuntimeError(f"llama-server exited unexpectedly (code={engine['proc'].returncode})")
        names = sorted(
            n for n in os.listdir(args["requests"]) if n.endswith(".json") and not n.startswith(".")
        )
        if not names:
            time.sleep(0.025)
            continue
        dispatched = False
        for name in names:
            with lock:
                if name in in_flight:
                    continue
                in_flight.add(name)
            dispatched = True

            def _run_one(req_name=name):
                try:
                    _process_file(engine, req_name)
                finally:
                    with lock:
                        in_flight.discard(req_name)

            executor.submit(_run_one)
        if not dispatched:
            time.sleep(0.02)
finally:
    executor.shutdown(wait=False)
    try:
        engine["proc"].terminate()
        engine["proc"].wait(timeout=5)
    except Exception:
        try:
            engine["proc"].kill()
        except Exception:
            pass
print("Shutting down cleanly", flush=True)
