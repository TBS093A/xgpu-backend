# Offline GGUF quantization & optional LoRA-merge job script for the `model-quantize` workload.
# Uses native `llama-quantize` (shipped with llama.cpp) for ultra-fast GGUF quantization and writes
# exact SHA-256 digest + compression telemetry to `/work/out/metrics.json`.

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

args = globals().get("ARGS") or {}


def _emit(pct, stage=None):
    val = max(0.0, min(100.0, float(pct)))
    if stage:
        print(f"XGPU_STAGE:{stage}", flush=True)
    print(f"XGPU_PROGRESS:{val:.1f}", flush=True)


def _find_llama_quantize():
    exe = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    server_bin = os.environ.get("XGPU_LLAMA_SERVER_BIN") or ""
    sibling = os.path.join(os.path.dirname(server_bin), exe) if server_bin else ""
    for candidate in (
        os.environ.get("XGPU_LLAMA_QUANTIZE_BIN"),
        sibling,
        shutil.which("llama-quantize"),
        shutil.which(exe),
    ):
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
        "llama-quantize binary not found on this node; run 'Install Tools -> llama-cpp' on the node first."
    )


def _find_gguf_input(model_dir, preferred=None):
    found = [
        os.path.join(root, fname)
        for root, _dirs, files in os.walk(model_dir)
        for fname in sorted(files)
        if fname.lower().endswith(".gguf") and "mmproj" not in fname.lower()
    ]
    if not found:
        return None
    if preferred:
        want = str(preferred).strip().lower()
        for path in found:
            if os.path.basename(path).lower() == want or path.lower().endswith(want):
                return path
    return found[0]


def _find_hf_converter(quantize_bin):
    candidates = [
        os.environ.get("XGPU_CONVERT_HF_TO_GGUF"),
        os.path.join(os.path.dirname(quantize_bin), "convert_hf_to_gguf.py"),
        shutil.which("convert_hf_to_gguf.py"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _merge_lora_if_needed(model_dir, base_dir, tmp_dir):
    if not base_dir or not os.path.isdir(base_dir):
        return model_dir
    if not os.path.isfile(os.path.join(model_dir, "adapter_config.json")):
        return model_dir
    _emit(15, "Merging LoRA adapter into base model")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_dir = os.path.join(tmp_dir, "merged_hf")
    os.makedirs(merged_dir, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float16, local_files_only=True)
    peft_model = PeftModel.from_pretrained(base, model_dir, local_files_only=True)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    tok.save_pretrained(merged_dir)
    return merged_dir


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_stem(filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    cleaned = re.sub(r"[-_](?:f16|f32|bf16|q[2-8]_[01k](?:_[sml])?|iq[1-4]_[a-z]+)$", "", stem, flags=re.I)
    return cleaned or stem


def _run_cmd(cmd, env, pct_start, pct_end, stage):
    _emit(pct_start, stage)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert proc.stdout is not None
    lines = 0
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
        lines += 1
        if lines % 12 == 0:
            pct = min(pct_end, pct_start + (pct_end - pct_start) * min(0.95, lines / 240.0))
            _emit(pct, stage)
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"Command failed (exit={code}): {' '.join(cmd[:3])}")


def main():
    started_at = time.perf_counter()
    out_dir = args["out"]
    quant_type = str(args["quant_type"]).upper()
    os.makedirs(out_dir, exist_ok=True)

    _emit(5, "Locating llama-quantize")
    quant_bin = _find_llama_quantize()
    env = dict(os.environ)
    bin_dir = os.path.dirname(os.path.abspath(quant_bin))
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = bin_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")

    with tempfile.TemporaryDirectory(prefix="xgpu-quant-") as tmp_dir:
        src_dir = _merge_lora_if_needed(args["model"], args.get("base_model"), tmp_dir)
        gguf_in = _find_gguf_input(src_dir, args.get("gguf_file"))

        if gguf_in is None:
            converter = _find_hf_converter(quant_bin)
            if converter is None:
                raise RuntimeError(
                    "Input AI model contains safetensors (not .gguf) and convert_hf_to_gguf.py is not installed "
                    "on this node. Supply an F16/Q8_0 GGUF AI model or install convert_hf_to_gguf.py."
                )
            gguf_in = os.path.join(tmp_dir, "model-f16.gguf")
            _run_cmd(
                [sys.executable, converter, src_dir, "--outfile", gguf_in, "--outtype", "f16"],
                env,
                20.0,
                55.0,
                "Converting Hugging Face weights to F16 GGUF",
            )

        in_bytes = os.path.getsize(gguf_in)
        stem = _clean_stem(gguf_in)
        out_name = f"{stem}-{quant_type.lower()}.gguf"
        out_path = os.path.join(out_dir, out_name)

        _run_cmd(
            [quant_bin, "--allow-requantize", gguf_in, out_path, quant_type],
            env,
            55.0,
            92.0,
            f"Quantizing to {quant_type}",
        )

    _emit(95, "Computing SHA-256 artifact digest")
    out_bytes = os.path.getsize(out_path)
    digest = _sha256_file(out_path)
    elapsed = round(max(0.01, time.perf_counter() - started_at), 2)
    ratio = round(in_bytes / out_bytes, 3) if out_bytes else 1.0
    metrics = {
        "quant_type": quant_type,
        "output_file": out_name,
        "input_bytes": in_bytes,
        "output_bytes": out_bytes,
        "output_mb": round(out_bytes / (1024 * 1024), 2),
        "compression_ratio": ratio,
        "duration_seconds": elapsed,
        "artifact_digest": f"sha256:{digest}",
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"Metrics:{json.dumps({'output_mb': metrics['output_mb'], 'compression_ratio': ratio, 'duration_seconds': elapsed, 'step': 1})}", flush=True)
    _emit(100, "Quantization complete")


if __name__ == "__main__":
    main()
