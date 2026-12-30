"""OpenAI-compatible inference gateway routes (/v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/images/generations, /v1/audio/transcriptions)."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from xgpu.auth.deps import principal_user, require_principal
from xgpu.auth.principal import Principal
from xgpu.authz.policy import AI_MODELS, ENDPOINTS, visible
from xgpu.catalog.models import AiModel
from xgpu.clock import utcnow
from xgpu.config import get_settings
from xgpu.db import SessionLocal, get_db
from xgpu.endpoints import service
from xgpu.endpoints.api_helpers import (
    _await_request_async,
    _extract_usage_and_timings,
    _observe_inference_metrics,
    _present_replicas,
    _resolve_endpoint_by_model,
    _wait_for,
)
from xgpu.endpoints.api_schemas import (
    POLL_SECONDS,
    ChatCompletionCreateSchema,
    EmbeddingsCreateSchema,
    ImageGenerationOpenAiSchema,
    OpenAiModelListSchema,
    OpenAiModelSchema,
    TextCompletionCreateSchema,
)
from xgpu.endpoints.models import REQUEST_OPEN, EndpointRequest, InferenceEndpoint, RequestStatus
from xgpu.endpoints.runtimes import format_embeddings_response
from xgpu.jobs import service as jobs
from xgpu.jobs.domain import JOB_TERMINAL, JobStatus
from xgpu.jobs.models import Job
from xgpu.observability import inference_ttft_seconds
from xgpu.storage.base import Storage
from xgpu.storage.deps import get_storage
from xgpu.tenancy.service import resolve_target_project

router = APIRouter()
_invoker = require_principal("inference:invoke")


def _openai_model_card(db: Session, endpoint: InferenceEndpoint) -> OpenAiModelSchema:
    replica_statuses, _is_loading, _progress = _present_replicas(db, endpoint)
    ready = any(r.ready for r in replica_statuses)
    params = endpoint.params or {}
    return OpenAiModelSchema(
        id=endpoint.name,
        created=int(endpoint.created_at.timestamp()) if endpoint.created_at else int(time.time()),
        xgpu_endpoint_id=endpoint.id,
        runtime=str(params.get("runtime") or "simple-transformers"),
        task=str(params.get("task") or "text-generation"),
        ready=ready,
        replicas=len(replica_statuses),
    )


@router.get("/v1/models", response_model=OpenAiModelListSchema)
def openai_list_models(
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible model catalog listing accessible inference endpoints (Cursor / OpenWebUI / LangChain)."""
    query = visible(db, actor, ENDPOINTS)
    if actor.endpoint_id is not None:
        query = query.filter(InferenceEndpoint.id == actor.endpoint_id)
    endpoints = query.order_by(InferenceEndpoint.created_at.desc()).all()
    return OpenAiModelListSchema(data=[_openai_model_card(db, ep) for ep in endpoints])


@router.get("/v1/models/{model_id:path}", response_model=OpenAiModelSchema)
def openai_get_model(
    model_id: str,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible single-model lookup by endpoint name or id."""
    endpoint = _resolve_endpoint_by_model(db, actor, model_id)
    return _openai_model_card(db, endpoint)


class _ChatSseStreamer:
    """Encapsulates SSE streaming state and disconnect cancellation for /v1/chat/completions."""

    def __init__(
        self,
        *,
        http_request: Request,
        request_id: str,
        revision_id: str | None,
        model_name: str,
        max_wait: float,
        started_at: float,
    ) -> None:
        self.http_request = http_request
        self.request_id = request_id
        self.revision_id = revision_id
        self.model_name = model_name
        self.max_wait = max_wait
        self.started_at = started_at
        self.sent = 0
        self.ttft = False
        self.ttft_s: float | None = None
        self.finished = False
        self.enrich_waits = 0

    def _cancel(self) -> None:
        with SessionLocal() as cancel_db:
            if service.cancel_request(cancel_db, self.request_id, utcnow()):
                cancel_db.commit()

    def _sse_data(
        self,
        delta: dict,
        finish_reason: str | None = None,
        usage: dict[str, int] | None = None,
        timings: dict[str, Any] | None = None,
    ) -> str:
        evt: dict[str, Any] = {
            "id": self.request_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": self.model_name,
            "revision_id": self.revision_id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            evt["usage"] = usage
        if timings is not None:
            evt["timings"] = timings
        return f"data: {json.dumps(evt)}\n\n"

    def _poll(self):
        with SessionLocal() as poll_db:
            row = poll_db.get(EndpointRequest, self.request_id)
            if row is None:
                return None
            return list(row.stream_chunks or []), row.status, row.output, row.error

    def _drain(self, chunks: list[str]) -> list[str]:
        if self.sent >= len(chunks):
            return []
        if not self.ttft:
            self.ttft_s = max(0.0, time.perf_counter() - self.started_at)
            inference_ttft_seconds.observe(self.ttft_s)
            self.ttft = True
        new_chunks = chunks[self.sent :]
        self.sent += len(new_chunks)
        return [self._sse_data({"content": tok}) for tok in new_chunks]

    def _terminal_frames(self, status: RequestStatus, output: Any, err: str | None) -> list[str] | None:
        if status == RequestStatus.DONE:
            frames: list[str] = []
            if self.sent == 0 and isinstance(output, dict) and output.get("text"):
                frames.append(self._sse_data({"content": str(output["text"])}))
            elapsed_s = max(0.0, time.perf_counter() - self.started_at)
            _observe_inference_metrics(output, elapsed_s=elapsed_s, observe_ttft=not self.ttft)
            usage, timings = _extract_usage_and_timings(output, elapsed_s=elapsed_s, ttft_s=self.ttft_s)
            frames.extend([self._sse_data({}, finish_reason="stop", usage=usage, timings=timings), "data: [DONE]\n\n"])
            return frames
        if status == RequestStatus.FAILED:
            return [
                f"data: {json.dumps({'id': self.request_id, 'error': err or 'inference failed'})}\n\n",
                "data: [DONE]\n\n",
            ]
        return None

    def _next_batch(self, idle_deadline: float, hard_deadline: float) -> tuple[list[str], bool, bool]:
        polled = self._poll()
        if polled is None:
            return [], True, False
        chunks, status, output, err = polled
        frames = self._drain(chunks)
        got_new = bool(frames)
        waiting_enrichment = (
            status == RequestStatus.DONE
            and isinstance(output, dict)
            and "tokens" in output
            and "timings" not in output
            and self.enrich_waits < 10
        )
        if waiting_enrichment:
            self.enrich_waits += 1
            return frames, False, got_new
        terminal = self._terminal_frames(status, output, err)
        if terminal is not None:
            return frames + terminal, True, got_new
        if not got_new and time.monotonic() >= min(idle_deadline, hard_deadline):
            self._cancel()
            return [self._sse_data({}, finish_reason="length"), "data: [DONE]\n\n"], True, False
        return frames, False, got_new

    async def events(self):
        now_mono = time.monotonic()
        idle_deadline = now_mono + self.max_wait
        hard_deadline = now_mono + max(self.max_wait, float(get_settings().endpoint_request_timeout_seconds))
        last_activity = now_mono
        try:
            while not await self.http_request.is_disconnected():
                frames, done, got_new = self._next_batch(idle_deadline, hard_deadline)
                if got_new:
                    now_mono = time.monotonic()
                    idle_deadline, last_activity = now_mono + self.max_wait, now_mono
                for frame in frames:
                    yield frame
                if done:
                    self.finished = True
                    return
                if time.monotonic() - last_activity >= 15.0:
                    last_activity = time.monotonic()
                    yield ": keepalive\n\n"
                await asyncio.sleep(POLL_SECONDS)
            self._cancel()
        except (asyncio.CancelledError, GeneratorExit):
            if not self.finished:
                self._cancel()
            raise


def _build_chat_sse_stream(
    *,
    http_request: Request,
    request_id: str,
    revision_id: str | None,
    model_name: str,
    max_wait: float,
    started_at: float,
) -> StreamingResponse:
    streamer = _ChatSseStreamer(
        http_request=http_request,
        request_id=request_id,
        revision_id=revision_id,
        model_name=model_name,
        max_wait=max_wait,
        started_at=started_at,
    )
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    if revision_id:
        headers["X-XGPU-Revision-Id"] = revision_id
    return StreamingResponse(streamer.events(), media_type="text/event-stream", headers=headers)


@router.post("/v1/chat/completions")
async def chat_completions(
    data: ChatCompletionCreateSchema,
    http_request: Request,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible chat completions with live token-by-token SSE streaming (I02 + I03)."""
    started_at = time.perf_counter()
    endpoint = _resolve_endpoint_by_model(db, actor, data.model)
    prompt = "\n".join(f"{m.role}: {m.content}" for m in data.messages)
    req_payload = {
        "prompt": prompt,
        "messages": [m.model_dump() for m in data.messages],
        "max_tokens": data.max_tokens,
        "max_new_tokens": data.max_tokens,
        "temperature": data.temperature,
        "stream": data.stream,
    }
    ep_req = service.submit_request(
        db, endpoint, req_payload, utcnow(), routing_key=data.routing_key
    )
    db.commit()
    request_id = ep_req.id
    revision_id = ep_req.revision_id
    max_wait = min(data.wait_seconds, get_settings().endpoint_max_wait_seconds)

    if data.stream:
        return _build_chat_sse_stream(
            http_request=http_request,
            request_id=request_id,
            revision_id=revision_id,
            model_name=data.model,
            max_wait=max_wait,
            started_at=started_at,
        )

    done_req = await _await_request_async(db, request_id, max_wait)
    if revision_id:
        response.headers["X-XGPU-Revision-Id"] = revision_id
    if done_req.status in REQUEST_OPEN:
        response.status_code = 202
        return {"id": done_req.id, "status": done_req.status.value, "revision_id": revision_id}
    if done_req.status == RequestStatus.FAILED:
        raise HTTPException(status_code=502, detail=done_req.error or "Inference failed")
    elapsed_s = max(0.0, time.perf_counter() - started_at)
    _observe_inference_metrics(done_req.output, elapsed_s=elapsed_s)
    usage, timings = _extract_usage_and_timings(done_req.output, elapsed_s=elapsed_s)
    text = (done_req.output or {}).get("text", "") if isinstance(done_req.output, dict) else str(done_req.output)
    payload: dict[str, Any] = {
        "id": done_req.id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": data.model,
        "revision_id": revision_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "timings": timings,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def _format_text_completion_response(
    done_req: EndpointRequest,
    *,
    model: str,
    revision_id: str | None,
    elapsed_s: float,
    stream: bool,
):
    _observe_inference_metrics(done_req.output, elapsed_s=elapsed_s)
    usage, timings = _extract_usage_and_timings(done_req.output, elapsed_s=elapsed_s)
    text = (done_req.output or {}).get("text", "") if isinstance(done_req.output, dict) else str(done_req.output)
    created_ts = int(time.time())
    if stream:
        chunk: dict[str, Any] = {
            "id": done_req.id,
            "object": "text_completion",
            "created": created_ts,
            "model": model,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        }
        if usage is not None:
            chunk["usage"] = usage

        async def _single_sse():
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _single_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    payload: dict[str, Any] = {
        "id": done_req.id,
        "object": "text_completion",
        "created": created_ts,
        "model": model,
        "revision_id": revision_id,
        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        "timings": timings,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


@router.post("/v1/completions")
async def text_completions(
    data: TextCompletionCreateSchema,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible legacy text completions (Continue / FIM / LangChain)."""
    started_at = time.perf_counter()
    endpoint = _resolve_endpoint_by_model(db, actor, data.model)
    prompt_str = data.prompt if isinstance(data.prompt, str) else "\n".join(str(p) for p in data.prompt)
    req_payload: dict[str, Any] = {
        "prompt": prompt_str,
        "max_tokens": data.max_tokens,
        "max_new_tokens": data.max_tokens,
        "temperature": data.temperature,
        "stream": False,
    }
    if data.stop is not None:
        req_payload["stop"] = data.stop
    ep_req = service.submit_request(db, endpoint, req_payload, utcnow(), routing_key=data.routing_key)
    db.commit()
    max_wait = min(data.wait_seconds, get_settings().endpoint_max_wait_seconds)
    done_req = await _await_request_async(db, ep_req.id, max_wait)
    if ep_req.revision_id:
        response.headers["X-XGPU-Revision-Id"] = ep_req.revision_id
    if done_req.status in REQUEST_OPEN:
        response.status_code = 202
        return {"id": done_req.id, "status": done_req.status.value, "revision_id": ep_req.revision_id}
    if done_req.status == RequestStatus.FAILED:
        raise HTTPException(status_code=502, detail=done_req.error or "Inference failed")
    return _format_text_completion_response(
        done_req,
        model=data.model,
        revision_id=ep_req.revision_id,
        elapsed_s=max(0.0, time.perf_counter() - started_at),
        stream=data.stream,
    )


@router.post("/v1/embeddings")
def create_embeddings(
    data: EmbeddingsCreateSchema,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    endpoint = _resolve_endpoint_by_model(db, actor, data.model)
    texts = [data.input] if isinstance(data.input, str) else list(data.input)
    ep_req = service.submit_request(
        db,
        endpoint,
        {"text": texts[0] if len(texts) == 1 else texts, "texts": texts},
        utcnow(),
        routing_key=data.routing_key,
    )
    db.commit()
    if ep_req.revision_id:
        response.headers["X-XGPU-Revision-Id"] = ep_req.revision_id
    done_req = _wait_for(
        db, ep_req.id, min(data.wait_seconds, get_settings().endpoint_max_wait_seconds)
    )
    if done_req.status in REQUEST_OPEN:
        response.status_code = 202
        return {"id": done_req.id, "status": done_req.status.value, "revision_id": ep_req.revision_id}
    if done_req.status == RequestStatus.FAILED:
        raise HTTPException(status_code=502, detail=done_req.error or "Embedding inference failed")
    out = done_req.output or {}
    if isinstance(out, dict) and "embeddings" in out:
        vectors = out["embeddings"]
    elif isinstance(out, dict) and "embedding" in out:
        vectors = [out["embedding"]]
    else:
        vectors = []
    prompt_tokens = sum(len(t.split()) for t in texts)
    return format_embeddings_response(model=data.model, vectors=vectors, prompt_tokens=prompt_tokens)


def _parse_image_size(size: str) -> tuple[int, int]:
    parts = size.lower().split("x")
    if len(parts) != 2:
        return 512, 512
    try:
        w, h = int(parts[0]), int(parts[1])
        w = max(64, min(2048, (w // 8) * 8))
        h = max(64, min(2048, (h // 8) * 8))
        return w, h
    except ValueError:
        return 512, 512


def _resolve_diffusion_model(db: Session, actor: Principal, model_ref: str) -> AiModel:
    models = visible(db, actor, AI_MODELS).all()
    if model_ref.isdigit():
        mid = int(model_ref)
        found = next((m for m in models if m.id == mid), None)
        if found is not None:
            return found
    found = next((m for m in models if m.name == model_ref), None)
    if found is None:
        found = next((m for m in models if model_ref.lower() in (m.name or "").lower()), None)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Diffusion model {model_ref!r} not found")
    return found


@router.post("/v1/images/generations")
async def openai_images_generations(
    data: ImageGenerationOpenAiSchema,
    response: Response,
    actor: Principal = Depends(require_principal("jobs:submit")),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    """OpenAI-compatible POST /v1/images/generations backed by XGPU image-generation GPU jobs."""
    ai_model = _resolve_diffusion_model(db, actor, data.model)
    width, height = _parse_image_size(data.size)
    is_fast = any(tok in (ai_model.name or "").lower() for tok in ("turbo", "lightning", "lcm", "schnell"))
    steps = data.steps if data.steps is not None else (4 if is_fast else 25)
    guidance = data.guidance_scale if data.guidance_scale is not None else (0.0 if is_fast else 7.0)
    user = principal_user(actor)
    target_pid = resolve_target_project(db, actor, None)

    job = jobs.submit_job(
        db,
        storage,
        user,
        "image-generation",
        {
            "ai_model_id": ai_model.id,
            "mode": "txt2img",
            "prompts": [data.prompt],
            "images": data.n,
            "images_per_task": data.n,
            "steps": steps,
            "guidance_scale": guidance,
            "width": width,
            "height": height,
            "seed": data.seed,
        },
        project_id=target_pid,
    )
    db.commit()

    deadline = time.monotonic() + data.wait_seconds
    cur_job = job
    while time.monotonic() < deadline and cur_job.status not in JOB_TERMINAL:
        await asyncio.sleep(0.5)
        db.expire_all()
        cur_job = db.get(Job, job.id) or cur_job

    if cur_job.status not in JOB_TERMINAL:
        response.status_code = 202
        return {"created": int(time.time()), "job_id": cur_job.id, "status": cur_job.status.value, "data": []}
    if cur_job.status != JobStatus.SUCCEEDED:
        raise HTTPException(status_code=502, detail=cur_job.error or "Image generation failed")

    prefix = (cur_job.result or {}).get("path") or ""
    img_keys = sorted(k for k in storage.list(prefix) if k.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    items: list[dict[str, Any]] = []
    for key in img_keys[: data.n]:
        if data.response_format == "b64_json":
            b64 = base64.b64encode(storage.read(key, 16 * 1024 * 1024)).decode("ascii")
            items.append({"b64_json": b64, "revised_prompt": data.prompt})
        else:
            items.append({"url": storage.presign_get(key), "revised_prompt": data.prompt})
    return {"created": int(time.time()), "job_id": cur_job.id, "data": items}


@router.post("/v1/audio/transcriptions")
async def openai_audio_transcriptions(
    request: Request,
    response: Response,
    actor: Principal = Depends(_invoker),
    db: Session = Depends(get_db),
):
    """OpenAI-compatible POST /v1/audio/transcriptions (accepts multipart form file or JSON audio_base64)."""
    ctype = (request.headers.get("content-type") or "").lower()
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        model_name = str(form.get("model") or "").strip()
        language = str(form.get("language") or "").strip() or None
        prompt = str(form.get("prompt") or "").strip() or None
        upload = form.get("file")
        if not model_name or upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=422, detail="multipart form requires 'model' and 'file'")
        raw_audio = await upload.read()
        if len(raw_audio) > 3 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio file exceeds 3 MiB limit")
        audio_b64 = base64.b64encode(raw_audio).decode("ascii")
        wait_seconds = 60.0
    else:
        body = await request.json()
        model_name = str(body.get("model") or "").strip()
        audio_b64 = str(body.get("audio_base64") or "").strip()
        language = body.get("language")
        prompt = body.get("prompt")
        wait_seconds = float(body.get("wait_seconds") or 60.0)
        if not model_name or not audio_b64:
            raise HTTPException(status_code=422, detail="JSON body requires 'model' and 'audio_base64'")

    endpoint = _resolve_endpoint_by_model(db, actor, model_name)
    req_payload: dict[str, Any] = {"audio_base64": audio_b64}
    if language:
        req_payload["language"] = language
    if prompt:
        req_payload["prompt"] = prompt
    ep_req = service.submit_request(db, endpoint, req_payload, utcnow())
    db.commit()
    if ep_req.revision_id:
        response.headers["X-XGPU-Revision-Id"] = ep_req.revision_id
    done_req = await _await_request_async(db, ep_req.id, min(wait_seconds, get_settings().endpoint_max_wait_seconds))
    if done_req.status in REQUEST_OPEN:
        response.status_code = 202
        return {"id": done_req.id, "status": done_req.status.value}
    if done_req.status == RequestStatus.FAILED:
        raise HTTPException(status_code=502, detail=done_req.error or "Transcription failed")
    out = done_req.output if isinstance(done_req.output, dict) else {"text": str(done_req.output or "")}
    text = str(out.get("text") or out.get("transcript") or out.get("transcription") or "")
    return {"text": text, "model": model_name, "revision_id": ep_req.revision_id}
