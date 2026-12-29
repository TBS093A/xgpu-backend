"""Unit tests for inference_scripts/serve.py pure helpers and InferenceServerParams.

serve.py imports torch/transformers, so pure helpers are extracted via AST and exercised
without requiring a GPU runtime in unit test CI.
"""

import ast
import json
import os
import re
from pathlib import Path

import pytest

from xgpu.workloads.inference_server import InferenceServerParams

SERVE = Path(__file__).resolve().parents[1] / "xgpu" / "workloads" / "inference_scripts" / "serve.py"
LLAMA_SERVE = Path(__file__).resolve().parents[1] / "xgpu" / "workloads" / "inference_scripts" / "llama_serve.py"
HELPERS = {
    "_extract_prompt",
    "_max_new_tokens",
    "_messages",
    "_text_input",
    "_model_weight_bytes",
    "_resolve_quantization",
    "_is_multimodal_config",
    "_generation_kwargs",
    "_plan_compute_first_device_map",
    "_dedup_unit_bytes",
    "_count_tokens",
    "_build_generation_metrics",
}
LLAMA_HELPERS = {"_is_primary_gguf", "_rank_gguf", "_select_gguf_model", "_merge_llama_timings"}
CONSTANTS = {"MAX_NEW_TOKENS", "DEFAULT_NEW_TOKENS", "AUTO_QUANT_VRAM_RATIO"}


def _helpers(script_path: Path = SERVE, names: set[str] = HELPERS) -> dict:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    keep = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", "") in CONSTANTS for t in node.targets)
        )
    ]
    namespace: dict = {"json": json, "os": os, "re": re}
    exec(compile(ast.Module(body=keep, type_ignores=[]), script_path.name, "exec"), namespace)
    return namespace


class ChatTokenizer:
    chat_template = "{% for m in messages %}...{% endfor %}"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        turns = "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
        return turns + "<|assistant|>"


class PlainTokenizer:
    chat_template = None


class Pipeline:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def test_a_bare_prompt_to_a_chat_model_is_wrapped_as_a_user_turn():
    text_input = _helpers()["_text_input"]
    got = text_input(Pipeline(ChatTokenizer()), {"prompt": "Write a haiku about GPUs."})
    assert got == "<|user|>Write a haiku about GPUs.<|assistant|>"


def test_chat_messages_keep_their_roles():
    text_input = _helpers()["_text_input"]
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    got = text_input(Pipeline(ChatTokenizer()), {"prompt": "system: Be brief.\nuser: Hi", "messages": messages})
    assert got == "<|system|>Be brief.<|user|>Hi<|assistant|>"


def test_a_model_without_a_chat_template_gets_the_plain_prompt():
    text_input = _helpers()["_text_input"]
    assert text_input(Pipeline(PlainTokenizer()), {"prompt": "Once upon a time"}) == "Once upon a time"


def test_max_new_tokens_reads_either_name_and_is_bounded():
    limit = _helpers()["_max_new_tokens"]
    assert limit({}) == 1024
    assert limit({"max_tokens": 50}) == 50
    assert limit({"max_new_tokens": 10**6}) == 8192


def test_resolve_quantization_auto_switches_to_4bit_when_weights_exceed_vram_budget():
    resolve = _helpers()["_resolve_quantization"]
    gib = 1024**3
    # 15 GiB model on 5 GiB free VRAM budget -> 4bit NF4
    assert resolve("auto", 0, 15 * gib, 5 * gib) == "4bit"
    # 1 GiB model on 5 GiB free VRAM budget -> full precision (none)
    assert resolve("auto", 0, 1 * gib, 5 * gib) == "none"
    # Explicit overrides respected on CUDA
    assert resolve("8bit", 0, 1 * gib, 5 * gib) == "8bit"
    assert resolve("none", 0, 15 * gib, 5 * gib) == "none"
    # CPU never uses bitsandbytes CUDA quantization
    assert resolve("4bit", -1, 15 * gib, 0) == "none"
    assert resolve("auto", -1, 15 * gib, 0) == "none"
    # Pre-Turing GPUs (e.g. Maxwell sm_50, Pascal sm_61) skip auto 4bit bitsandbytes NF4
    assert resolve("auto", 0, 15 * gib, 3 * gib, compute_capability=(5, 0)) == "none"
    assert resolve("auto", 0, 15 * gib, 3 * gib, compute_capability=(6, 1)) == "none"
    # Turing/Ampere+ (sm_75+) enable auto 4bit NF4 when weights exceed VRAM budget
    assert resolve("auto", 0, 15 * gib, 5 * gib, compute_capability=(8, 6)) == "4bit"


def test_is_multimodal_config_detects_vlm_and_ignores_text_only(tmp_path):
    is_mm = _helpers()["_is_multimodal_config"]
    gemma4 = tmp_path / "gemma4"
    gemma4.mkdir()
    (gemma4 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "vision_config": {"hidden_size": 768},
                "audio_config": {"hidden_size": 512},
                "text_config": {"hidden_size": 2560},
            }
        ),
        encoding="utf-8",
    )
    assert is_mm(str(gemma4)) is True

    qwen = tmp_path / "qwen"
    qwen.mkdir()
    (qwen / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}),
        encoding="utf-8",
    )
    assert is_mm(str(qwen)) is False


def test_generation_kwargs_handles_greedy_and_sampling():
    gen = _helpers()["_generation_kwargs"]
    assert gen({"temperature": 0.0, "max_new_tokens": 64}) == {"max_new_tokens": 64, "do_sample": False}
    assert gen({"temperature": 0.7, "top_p": 0.9, "max_tokens": 128}) == {
        "max_new_tokens": 128,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
    }


def test_model_weight_bytes_prefers_safetensors(tmp_path):
    measure = _helpers()["_model_weight_bytes"]
    (tmp_path / "model.safetensors").write_bytes(b"a" * 100)
    (tmp_path / "pytorch_model.bin").write_bytes(b"b" * 250)
    assert measure(str(tmp_path)) == 100


def test_inference_server_params_defaults_and_validation():
    params = InferenceServerParams(ai_model_id=4, task="text-generation")
    assert params.quantization == "auto"
    assert params.device_map == "auto"

    custom = InferenceServerParams(
        ai_model_id=4, task="text-generation", quantization="4bit", device_map="single"
    )
    assert custom.quantization == "4bit"
    assert custom.device_map == "single"

    with pytest.raises(ValueError):
        InferenceServerParams(ai_model_id=4, task="text-generation", quantization="2bit")


def test_compute_first_device_map_pins_oversized_embeddings_and_media_to_cpu_and_packs_layers_on_gpu():
    plan = _helpers()["_plan_compute_first_device_map"]
    gib = 1024**3
    units = [
        {"name": "model.language_model.embed_tokens", "bytes": int(1.25 * gib), "kind": "embedding", "tied": True, "order": 0},
        {"name": "model.language_model.embed_tokens_per_layer", "bytes": int(5.25 * gib), "kind": "embedding", "tied": False, "order": 1},
        {"name": "model.vision_tower", "bytes": int(0.8 * gib), "kind": "media", "tied": False, "order": 2},
        {"name": "model.audio_tower", "bytes": int(0.4 * gib), "kind": "media", "tied": False, "order": 3},
        *[
            {"name": f"model.language_model.layers.{i}", "bytes": int(0.055 * gib), "kind": "layer", "tied": False, "order": 10 + i}
            for i in range(42)
        ],
        {"name": "model.language_model.norm", "bytes": 10240, "kind": "other", "tied": False, "order": 100},
        {"name": "lm_head", "bytes": int(1.25 * gib), "kind": "other", "tied": True, "order": 101},
    ]
    dmap = plan(units, int(4.4 * gib), task="text-generation")
    assert dmap is not None
    # Huge untied PLE embedding + unused vision/audio towers go to CPU
    assert dmap["model.language_model.embed_tokens_per_layer"] == "cpu"
    assert dmap["model.vision_tower"] == "cpu"
    assert dmap["model.audio_tower"] == "cpu"
    # Tied embed_tokens + lm_head share GPU 0, and ALL 42 quantized transformer layers fit on GPU 0!
    assert dmap["model.language_model.embed_tokens"] == 0
    assert dmap["lm_head"] == 0
    assert all(dmap[f"model.language_model.layers.{i}"] == 0 for i in range(42))


def test_compute_first_device_map_returns_none_when_full_model_fits_vram():
    plan = _helpers()["_plan_compute_first_device_map"]
    gib = 1024**3
    units = [
        {"name": "embed_tokens", "bytes": int(0.3 * gib), "kind": "embedding", "tied": True, "order": 0},
        {"name": "layers.0", "bytes": int(0.5 * gib), "kind": "layer", "tied": False, "order": 1},
        {"name": "lm_head", "bytes": int(0.3 * gib), "kind": "other", "tied": True, "order": 2},
    ]
    assert plan(units, int(4.4 * gib), task="text-generation") is None


def test_inline_python_command_compresses_serve_script_below_windows_32kb_limit():
    import subprocess
    import sys

    from xgpu.workloads.script_runner import extract_command_args, inline_python_command

    serve_src = SERVE.read_text(encoding="utf-8")
    cmd = inline_python_command(serve_src, {"task": "text-generation", "model": "/work/in/model"})
    assert len(cmd[2]) < 16_000, f"compressed serve.py command too long for Windows: {len(cmd[2])}"
    assert extract_command_args(cmd) == {"task": "text-generation", "model": "/work/in/model"}

    llama_src = LLAMA_SERVE.read_text(encoding="utf-8")
    assert "--spec-draft-n-max" in llama_src
    assert "--spec-draft-p-min" in llama_src
    assert "--draft-max" not in llama_src
    llama_cmd = inline_python_command(llama_src, {"task": "text-generation", "model": "/work/in/model", "runtime": "llama-cpp"})
    assert len(llama_cmd[2]) < 10_000, f"compressed llama_serve.py command too long for Windows: {len(llama_cmd[2])}"

    # Verify a compressed script executes cleanly and receives ARGS
    big_script = "# " + ("x" * 15_000) + "\nprint(ARGS['greeting'])\n"
    run_cmd = inline_python_command(big_script, {"greeting": "hello-compressed"})
    assert len(run_cmd[2]) < 2_000
    proc = subprocess.run([sys.executable, *run_cmd[1:]], check=True, capture_output=True, text=True)
    assert proc.stdout.strip() == "hello-compressed"


def test_build_generation_metrics_computes_tokens_per_second_ttft_and_itl():
    helpers = _helpers()
    build = helpers["_build_generation_metrics"]
    count = helpers["_count_tokens"]

    class DummyTokenizer:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    assert count(DummyTokenizer(), "hello world gpu") == 3
    assert count(None, "hello world") == 2

    # Streaming / step-level case: 21 completion tokens over 2.2s total, 0.2s TTFT -> 20 tokens in 2.0s = 10.0 decode tok/s
    stream_metrics = build(15, 21, started_at=100.0, first_token_at=100.2, finished_at=102.2, peak_vram_mb=2048)
    assert stream_metrics["usage"] == {"prompt_tokens": 15, "completion_tokens": 21, "total_tokens": 36}
    timings = stream_metrics["timings"]
    assert timings["ttft_ms"] == 200.0
    assert timings["decode_ms"] == 2000.0
    assert timings["total_ms"] == 2200.0
    assert timings["decode_tokens_per_second"] == 10.0
    assert timings["inter_token_latency_ms"] == 100.0
    assert timings["tokens_per_second"] == pytest.approx(9.55, abs=0.05)
    assert timings["peak_vram_mb"] == 2048

    # Non-streaming case: no first_token_at
    sync_metrics = build(10, 40, started_at=10.0, first_token_at=None, finished_at=12.0, peak_vram_mb=None)
    assert sync_metrics["timings"]["ttft_ms"] is None
    assert sync_metrics["timings"]["tokens_per_second"] == 20.0
    assert sync_metrics["timings"]["decode_tokens_per_second"] == 20.0
    assert sync_metrics["timings"]["inter_token_latency_ms"] == 50.0


def test_select_gguf_model_and_merge_llama_timings(tmp_path):
    helpers = _helpers(LLAMA_SERVE, LLAMA_HELPERS)
    select = helpers["_select_gguf_model"]
    merge = helpers["_merge_llama_timings"]

    (tmp_path / "mmproj-model-f16.gguf").write_bytes(b"p")
    (tmp_path / "model-q8_0.gguf").write_bytes(b"8")
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"4")
    assert Path(select(str(tmp_path))).name == "model-Q4_K_M.gguf"
    assert Path(select(str(tmp_path), preferred="model-q8_0.gguf")).name == "model-q8_0.gguf"

    base = {
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "timings": {
            "ttft_ms": None,
            "prefill_ms": None,
            "decode_ms": None,
            "total_ms": 500.0,
            "tokens_per_second": 0.0,
            "decode_tokens_per_second": 0.0,
            "inter_token_latency_ms": None,
            "peak_vram_mb": 1400,
        },
    }
    merged = merge(
        {
            "prompt_n": 24,
            "prompt_ms": 18.5,
            "predicted_n": 96,
            "predicted_ms": 480.0,
            "predicted_per_second": 200.0,
            "predicted_per_token_ms": 5.0,
        },
        base,
    )
    assert merged["usage"] == {"prompt_tokens": 24, "completion_tokens": 96, "total_tokens": 120}
    assert merged["timings"]["ttft_ms"] == 18.5
    assert merged["timings"]["decode_tokens_per_second"] == 200.0
    assert merged["timings"]["inter_token_latency_ms"] == 5.0

    llama_params = InferenceServerParams(
        ai_model_id=7,
        task="text-generation",
        runtime="llama-cpp",
        parallel_slots=8,
        context_length=8192,
        kv_cache_quant="q8_0",
        compile_model=True,
    )
    assert llama_params.runtime == "llama-cpp"
    assert llama_params.parallel_slots == 8
    assert llama_params.kv_cache_quant == "q8_0"
    assert llama_params.compile_model is True
