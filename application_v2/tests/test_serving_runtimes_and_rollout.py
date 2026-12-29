"""Swappable serving runtimes, OpenAI-style SSE streaming and canary rollout."""

from __future__ import annotations

import pytest
from xgpu.endpoints.runtimes import (
    EndpointRolloutController,
    RevisionState,
    format_embeddings_response,
    get_serving_runtime,
    stream_chat_completion_sse,
)


def test_runtimes_sse_streaming_and_canary_rollback() -> None:
    # I01: vLLM & llama-cpp continuous batching + tensor parallel reservation check; simple-transformers fallback
    vllm = get_serving_runtime("vllm")
    plan = vllm.validate_reservation(
        gpu_count=2, vram_mb_per_gpu=24576, model_weights_mb=32000, tensor_parallel_size=2
    )
    assert plan["continuous_batching"] is True and plan["tensor_parallel_size"] == 2
    llama = get_serving_runtime("llama-cpp")
    llama_plan = llama.validate_reservation(gpu_count=1, vram_mb_per_gpu=6144, model_weights_mb=1200)
    assert llama_plan["continuous_batching"] is True and llama_plan["max_concurrent_requests"] >= 16
    simple = get_serving_runtime("simple-transformers")
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        simple.validate_reservation(gpu_count=2, vram_mb_per_gpu=24576, model_weights_mb=4000, tensor_parallel_size=2)

    # I02: SSE yields first token immediately before full stream finishes & stops on disconnect
    disconnected = {"flag": False}
    gen = stream_chat_completion_sse(
        request_id="chatcmpl-1",
        model="llama-3",
        token_stream=["Hello", " ", "world", "!"],
        is_disconnected=lambda: disconnected["flag"],
    )
    first_chunk = next(gen)
    assert '"content": "Hello"' in first_chunk
    disconnected["flag"] = True
    assert list(gen) == []  # client disconnect cancelled generation immediately!

    emb = format_embeddings_response(model="bge-large", vectors=[[0.1, 0.2]], prompt_tokens=4)
    assert emb["object"] == "list" and emb["usage"]["total_tokens"] == 4

    # I03: Canary shift blocked until warmed-up ACTIVE; weighted routing & instant rollback
    rc = EndpointRolloutController()
    r1 = rc.create_revision(endpoint_id="ep-chat", model_version_id="mv-1", runtime_id="vllm")
    rc.mark_revision_ready(endpoint_id="ep-chat", revision_id=r1.revision_id, ready_replicas=2)
    assert r1.traffic_weight == 100

    r2 = rc.create_revision(endpoint_id="ep-chat", model_version_id="mv-2", runtime_id="sglang")
    with pytest.raises(RuntimeError, match="WARMING_UP"):
        rc.set_canary_weights(endpoint_id="ep-chat", weights_by_revision={r1.revision_id: 90, r2.revision_id: 10})

    rc.mark_revision_ready(endpoint_id="ep-chat", revision_id=r2.revision_id, ready_replicas=1)
    rc.set_canary_weights(endpoint_id="ep-chat", weights_by_revision={r1.revision_id: 80, r2.revision_id: 20})
    assert rc.route_request(endpoint_id="ep-chat", bucket_0_to_99=10).revision_id == r1.revision_id
    assert rc.route_request(endpoint_id="ep-chat", bucket_0_to_99=85).revision_id == r2.revision_id

    rc.rollback_to(endpoint_id="ep-chat", target_revision_id=r1.revision_id)
    assert r1.traffic_weight == 100 and r2.state == RevisionState.DRAINING
