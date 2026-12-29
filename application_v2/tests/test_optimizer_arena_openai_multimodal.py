"""Tests for Etap 1 Core Power-Up: Auto-Optimizer/GPU Profiler, Eval Arena (LLM-as-a-Judge), and OpenAI multimodal routes."""

from __future__ import annotations

import base64

from xgpu.db import unit_of_work
from xgpu.experiments.arena import evaluate_deterministic_checks, parse_judge_verdict
from xgpu.experiments.models import Experiment, ExperimentRun, RunMetric


def test_auto_optimizer_gguf_speculative_and_heterogeneous_sharding(client, api, storage):
    alice = api.user("alice_opt")
    # Two heterogeneous ONLINE GPUs: 6 GB RTX A2000 + 4 GB GTX 960M
    api.server(alice, name="gpu-a2000", gpu_memory_mb=6144, capabilities=("inference-server",))
    api.server(alice, name="gpu-960m", gpu_memory_mb=4096, capabilities=("inference-server",))

    # 1. 3B GGUF model + 0.5B same-family draft GGUF -> llama-cpp + speculative decoding
    main_m = client.post(
        "/ai/models",
        headers=alice,
        json={"name": "Qwen2.5-3B-Instruct-Q4_K_M.gguf", "architecture": "LLM", "task": "text-generation"},
    ).json()
    storage.put(main_m["path"] + "qwen2.5-3b-q4_k_m.gguf", b"gguf")
    draft_m = client.post(
        "/ai/models",
        headers=alice,
        json={"name": "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", "architecture": "LLM", "task": "text-generation"},
    ).json()
    storage.put(draft_m["path"] + "qwen2.5-0.5b-q4_k_m.gguf", b"gguf")

    resp = client.post(
        "/endpoints/optimize-plan",
        headers=alice,
        json={"ai_model_id": main_m["id"], "target_context_length": 4096},
    )
    assert resp.status_code == 200, resp.text
    plan = resp.json()
    assert plan["recommended_params"]["runtime"] == "llama-cpp"
    assert plan["recommended_params"]["draft_model_id"] == draft_m["id"]
    assert plan["fit_status"] == "single_gpu"
    assert plan["placement_nodes"][0]["server_name"] == "gpu-a2000"

    # 2. Large 9B GGUF (~6.3 GB) exceeds 6 GB single GPU -> Pipeline Parallelism across both heterogeneous GPUs!
    big_m = client.post(
        "/ai/models",
        headers=alice,
        json={"name": "Llama-3.1-9B-Q4_K_M.gguf", "architecture": "LLM", "task": "text-generation"},
    ).json()
    resp2 = client.post(
        "/endpoints/optimize-plan",
        headers=alice,
        json={"ai_model_id": big_m["id"], "target_context_length": 4096},
    )
    assert resp2.status_code == 200, resp2.text
    plan2 = resp2.json()
    assert plan2["fit_status"] == "multi_host_sharded"
    assert plan2["recommended_params"]["sharding_strategy"] == "pipeline"
    assert plan2["recommended_params"]["nodes"] == 2
    weights = plan2["recommended_params"]["shard_weights"]
    assert isinstance(weights, list) and len(weights) == 2 and weights[0] > weights[1]

    # 3. MCP endpoints.optimize_plan works end-to-end
    rpc = client.post(
        "/mcp",
        headers=alice,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "endpoints.optimize_plan", "arguments": {"ai_model_id": main_m["id"]}},
        },
    )
    assert rpc.status_code == 200 and not rpc.json()["result"].get("isError"), rpc.text


def test_eval_arena_deterministic_llm_judge_and_experiment_logging(client, api, monkeypatch):
    alice = api.user("alice_arena")
    org = client.post("/organizations", headers=alice, json={"name": "Arena Lab", "slug": "arena-lab"}).json()
    proj = client.post(f"/organizations/{org['id']}/projects", headers=alice, json={"name": "Evals", "slug": "evals"}).json()

    # Rubrics catalog endpoint
    rubrics = client.get("/experiments/v1/arena/rubrics", headers=alice)
    assert rubrics.status_code == 200
    assert any(r["id"] == "coding" for r in rubrics.json()["rubrics"])

    # Unit checks for deterministic evaluator & judge parser
    det = evaluate_deterministic_checks('{"answer": 42}', {"must_contain": ["42"], "json_valid": True})
    assert det["passed"] is True and det["pass_rate"] == 1.0
    verdict = parse_judge_verdict(
        '```json\n{"overall": 9.5, "accuracy": 10, "clarity": 9, "instruction_following": 9, "rationale": "Exact"}\n```'
    )
    assert verdict["overall"] == 9.5 and verdict["parsed_json"] is True

    # Create 2 candidate endpoints + 1 judge endpoint
    m = client.post("/ai/models", headers=alice, json={"name": "Qwen2.5-0.5B", "architecture": "LLM", "task": "text-generation"}).json()
    ep_a = client.post(
        "/endpoints",
        headers=alice,
        json={"name": "cand-fast", "min_replicas": 0, "max_replicas": 1, "params": {"ai_model_id": m["id"], "task": "text-generation", "runtime": "llama-cpp", "device": "CPU"}},
    ).json()
    ep_b = client.post(
        "/endpoints",
        headers=alice,
        json={"name": "cand-slow", "min_replicas": 0, "max_replicas": 1, "params": {"ai_model_id": m["id"], "task": "text-generation", "runtime": "simple-transformers", "device": "CPU"}},
    ).json()
    judge = client.post(
        "/endpoints",
        headers=alice,
        json={"name": "judge-llm", "min_replicas": 0, "max_replicas": 1, "params": {"ai_model_id": m["id"], "task": "text-generation", "runtime": "llama-cpp", "device": "CPU"}},
    ).json()

    def fake_invoke(_db, ep, prompt_text, **_kwargs):
        if ep.id == judge["id"]:
            score = 9.0 if "matrix multiplication" in prompt_text else 5.0
            return {
                "status": "DONE",
                "text": f'{{"overall": {score}, "accuracy": {score}, "clarity": {score}, "instruction_following": {score}, "rationale": "Scored"}}',
                "error": None,
                "latency_ms": 80.0,
                "ttft_ms": 20.0,
                "decode_tok_s": 100.0,
            }
        if ep.id == ep_a["id"]:
            return {"status": "DONE", "text": "GPU tensor cores accelerate matrix multiplication.", "error": None, "latency_ms": 120.0, "ttft_ms": 30.0, "decode_tok_s": 180.0}
        return {"status": "DONE", "text": "Something vague.", "error": None, "latency_ms": 400.0, "ttft_ms": 120.0, "decode_tok_s": 25.0}

    monkeypatch.setattr("xgpu.experiments.arena._invoke_endpoint_sync", fake_invoke)

    resp = client.post(
        "/experiments/v1/arena/run",
        headers=alice,
        json={
            "name": "Qwen Fast vs Slow",
            "candidate_endpoint_ids": [ep_a["id"], ep_b["id"]],
            "prompts": [{"prompt": "Explain GPU tensor cores.", "must_contain": ["matrix"]}],
            "judge_endpoint_id": judge["id"],
            "rubric": "general",
            "project_id": proj["id"],
            "save_to_experiment": True,
        },
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()
    assert result["experiment_id"] is not None
    assert result["leaderboard"][0]["endpoint_id"] == ep_a["id"]
    assert result["leaderboard"][0]["rank"] == 1
    assert result["leaderboard"][0]["overall_score"] == 9.0
    assert result["leaderboard"][0]["win_rate"] == 1.0

    # Verify Experiment, Runs & RunMetrics were logged cleanly
    with unit_of_work() as db:
        exp = db.get(Experiment, result["experiment_id"])
        assert exp is not None
        runs = db.query(ExperimentRun).filter(ExperimentRun.experiment_id == exp.id).all()
        assert len(runs) == 2
        metrics = db.query(RunMetric).filter(RunMetric.run_id.in_([r.id for r in runs])).all()
        assert any(pt.name == "arena_score" for pt in metrics)


def test_openai_audio_transcriptions_and_images_routes(client, api, storage):
    alice = api.user("alice_oai")
    bad = client.post("/v1/audio/transcriptions", headers=alice, json={"model": ""})
    assert bad.status_code == 422

    m = client.post("/ai/models", headers=alice, json={"name": "whisper-tiny", "architecture": "AUDIO", "task": "automatic-speech-recognition"}).json()
    ep = client.post(
        "/endpoints",
        headers=alice,
        json={"name": "whisper-ep", "min_replicas": 0, "max_replicas": 1, "params": {"ai_model_id": m["id"], "task": "text-generation", "runtime": "simple-transformers", "device": "CPU"}},
    ).json()
    queued = client.post(
        "/v1/audio/transcriptions",
        headers=alice,
        json={"model": ep["name"], "audio_base64": base64.b64encode(b"RIFF0000WAVE").decode(), "wait_seconds": 0},
    )
    assert queued.status_code == 202, queued.text

    diff = client.post("/ai/models", headers=alice, json={"name": "sd-turbo-oai", "architecture": "DIFFUSION", "task": "text-to-image"}).json()
    storage.put(diff["path"] + "model_index.json", b'{"_class_name":"StableDiffusionPipeline"}')
    img_q = client.post(
        "/v1/images/generations",
        headers=alice,
        json={"model": diff["name"], "prompt": "a glowing neon gpu", "n": 1, "size": "512x512", "wait_seconds": 0},
    )
    assert img_q.status_code == 202 and img_q.json()["job_id"], img_q.text

    # Multipart audio transcription upload & 404 unknown diffusion model
    mp = client.post(
        "/v1/audio/transcriptions",
        headers=alice,
        data={"model": ep["name"], "language": "en"},
        files={"file": ("clip.wav", b"RIFF0000WAVE", "audio/wav")},
    )
    assert mp.status_code in (200, 202), mp.text
    missing_img = client.post(
        "/v1/images/generations",
        headers=alice,
        json={"model": "nonexistent-diffusion", "prompt": "test", "wait_seconds": 0},
    )
    assert missing_img.status_code == 404


def test_optimizer_and_arena_additional_branches(client, api, storage, monkeypatch):
    bob = api.user("bob_opt_full")
    # Homogeneous pair (2x 8 GB) -> Tensor Parallelism for 12B model, CPU offload for 70B model
    api.server(bob, name="gpu-h1", gpu_memory_mb=8192, capabilities=("inference-server",))
    api.server(bob, name="gpu-h2", gpu_memory_mb=8192, capabilities=("inference-server",))

    m_tp = client.post("/ai/models", headers=bob, json={"name": "Qwen2.5-14B-Q4_K_M.gguf", "architecture": "LLM", "task": "text-generation"}).json()
    p_tp = client.post("/endpoints/optimize-plan", headers=bob, json={"ai_model_id": m_tp["id"]}).json()
    assert p_tp["fit_status"] == "multi_host_sharded" and p_tp["recommended_params"]["sharding_strategy"] == "tensor"

    m_huge = client.post("/ai/models", headers=bob, json={"name": "Llama-70B-Q4_K_M.gguf", "architecture": "LLM", "task": "text-generation"}).json()
    p_huge = client.post("/endpoints/optimize-plan", headers=bob, json={"ai_model_id": m_huge["id"]}).json()
    assert p_huge["fit_status"] == "cpu_offload" and p_huge["warnings"]

    m_sf = client.post("/ai/models", headers=bob, json={"name": "Mistral-7B-Instruct", "architecture": "LLM", "task": "text-generation"}).json()
    p_sf = client.post("/endpoints/optimize-plan", headers=bob, json={"ai_model_id": m_sf["id"]}).json()
    assert p_sf["recommended_params"]["runtime"] == "simple-transformers" and p_sf["recommended_params"]["quantization"] == "4bit"

    m_emb = client.post("/ai/models", headers=bob, json={"name": "bge-small", "architecture": "EMBEDDING", "task": "feature-extraction"}).json()
    p_emb = client.post("/endpoints/optimize-plan", headers=bob, json={"ai_model_id": m_emb["id"]}).json()
    assert p_emb["recommended_params"]["task"] == "embeddings"

    # Deterministic failure checks + non-JSON judge fallback + dataset JSONL loading
    fail_det = evaluate_deterministic_checks(
        "bad forbidden text",
        {"must_contain": ["expected"], "must_not_contain": ["forbidden"], "regex": r"\d+", "json_valid": True, "min_chars": 100, "max_chars": 5},
    )
    assert fail_det["passed"] is False and len(fail_det["failures"]) == 6
    fb = parse_judge_verdict("Great answer overall: 8/10")
    assert fb["overall"] == 8.0 and fb["parsed_json"] is False

    ds = api.dataset(bob, {"prompts.jsonl": b'{"prompt": "What is 2+2?", "must_contain": ["4"]}\n', "extra.txt": b"Name a GPU brand.\n"}, name="arena-ds")
    ep1 = client.post("/endpoints", headers=bob, json={"name": "ep-1", "min_replicas": 0, "max_replicas": 1, "params": {"ai_model_id": m_emb["id"], "task": "text-generation", "runtime": "llama-cpp", "device": "CPU"}}).json()
    ep2 = client.post("/endpoints", headers=bob, json={"name": "ep-2", "min_replicas": 0, "max_replicas": 1, "params": {"ai_model_id": m_emb["id"], "task": "text-generation", "runtime": "llama-cpp", "device": "CPU"}}).json()
    monkeypatch.setattr(
        "xgpu.experiments.arena._invoke_endpoint_sync",
        lambda _db, ep, _p, **_kw: {"status": "DONE", "text": "4 NVIDIA" if ep.id == ep1["id"] else "wrong", "error": None, "latency_ms": 50.0, "ttft_ms": 10.0, "decode_tok_s": 120.0},
    )
    rpc = client.post(
        "/mcp",
        headers=bob,
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "experiments.run_eval_arena", "arguments": {"name": "DS Arena", "candidate_endpoint_ids": [ep1["id"], ep2["id"]], "dataset_id": ds["id"]}}},
    )
    assert rpc.status_code == 200 and not rpc.json()["result"].get("isError"), rpc.text
    assert rpc.json()["result"]["structuredContent"]["prompts_count"] == 2
