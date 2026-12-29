"""Tests for AI model taxonomy segregation (LLM, dLLM, LNN, SSM, VLM, Diffusion, Audio, Embedding, Other) & tasks."""

from __future__ import annotations

from xgpu.catalog.taxonomy import classify_ai_model


def test_classify_ai_model_covers_llm_dllm_lnn_ssm_vlm_diffusion_audio_embedding():
    assert classify_ai_model(name="Qwen/Qwen2.5-1.5B-Instruct") == ("LLM", "text-generation")
    assert classify_ai_model(name="GSAI-ML/LLaDA-8B-Instruct") == ("DLLM", "text-generation")
    assert classify_ai_model(name="Dream-org/Dream-v0-Instruct-7B") == ("DLLM", "text-generation")
    assert classify_ai_model(name="LiquidAI/LFM2-1.2B") == ("LNN", "text-generation")
    assert classify_ai_model(name="state-spaces/mamba-2.8b-hf") == ("SSM", "text-generation")
    assert classify_ai_model(name="google/gemma-4-E4B-it") == ("VLM", "image-text-to-text")
    assert classify_ai_model(name="stabilityai/sd-turbo") == ("DIFFUSION", "text-to-image")
    assert classify_ai_model(name="openai/whisper-large-v3") == ("AUDIO", "automatic-speech-recognition")
    assert classify_ai_model(name="hexgrad/Kokoro-82M") == ("AUDIO", "text-to-speech")
    assert classify_ai_model(name="BAAI/bge-large-en-v1.5") == ("EMBEDDING", "feature-extraction")
    assert classify_ai_model(name="custom-unnamed-weights") == ("OTHER", "other")


def test_ai_model_taxonomy_api_filters_counts_and_updates(client, api):
    alice = api.user("alice_tax")

    m_llm = client.post("/ai/models", json={"name": "Qwen/Qwen2.5-7B-Instruct"}, headers=alice).json()
    m_dllm = client.post("/ai/models", json={"name": "GSAI-ML/LLaDA-8B-Instruct"}, headers=alice).json()
    m_lnn = client.post("/ai/models", json={"name": "LiquidAI/LFM2-2.6B"}, headers=alice).json()
    m_img = client.post("/ai/models", json={"name": "stabilityai/sd-turbo"}, headers=alice).json()
    m_custom = client.post(
        "/ai/models",
        json={"name": "My Internal Model", "architecture": "LNN", "task": "text-classification", "tags": ["edge"]},
        headers=alice,
    ).json()

    assert (m_llm["architecture"], m_llm["task"]) == ("LLM", "text-generation")
    assert (m_dllm["architecture"], m_dllm["task"]) == ("DLLM", "text-generation")
    assert (m_lnn["architecture"], m_lnn["task"]) == ("LNN", "text-generation")
    assert (m_img["architecture"], m_img["task"]) == ("DIFFUSION", "text-to-image")
    assert (m_custom["architecture"], m_custom["task"], m_custom["tags"]) == ("LNN", "text-classification", ["edge"])

    # Taxonomy endpoint returns canonical options with live counts
    tax = client.get("/ai/models/taxonomy", headers=alice)
    assert tax.status_code == 200, tax.text
    body = tax.json()
    assert body["total"] == 5
    arch_map = {item["value"]: item["count"] for item in body["architectures"]}
    assert arch_map["LLM"] == 1
    assert arch_map["DLLM"] == 1
    assert arch_map["LNN"] == 2
    assert arch_map["DIFFUSION"] == 1

    # Filter by architecture
    lnn_only = client.get("/ai/models?architecture=LNN", headers=alice).json()["items"]
    assert {m["id"] for m in lnn_only} == {m_lnn["id"], m_custom["id"]}

    # Filter by task
    img_only = client.get("/ai/models?task=text-to-image", headers=alice).json()["items"]
    assert [m["id"] for m in img_only] == [m_img["id"]]

    # Update / re-categorize via PUT
    updated = client.put(
        f"/ai/models/{m_custom['id']}",
        json={"architecture": "DLLM", "task": "text-generation"},
        headers=alice,
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["architecture"] == "DLLM"
    assert updated.json()["task"] == "text-generation"

    # Reject unknown architecture cleanly with 422
    bad = client.get("/ai/models?architecture=UNKNOWN_ARCH", headers=alice)
    assert bad.status_code == 422
