"""Inference endpoint stress-test & throughput benchmark runner backed by ExperimentRun + MetricSink."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session, joinedload

from xgpu.clock import utcnow
from xgpu.compute.models import Server
from xgpu.db import SessionLocal
from xgpu.endpoints import service as endpoint_service
from xgpu.endpoints.lifecycle import _percentile, _safe_float, _safe_int
from xgpu.endpoints.models import REQUEST_OPEN, EndpointRequest, InferenceEndpoint, RequestStatus
from xgpu.experiments.auto_log import ensure_experiment
from xgpu.experiments.metrics_sink import MetricPoint, PostgresMetricSink
from xgpu.experiments.models import Experiment, ExperimentRun
from xgpu.experiments.reproducibility import RunManifest
from xgpu.jobs.domain import ATTEMPT_ACTIVE
from xgpu.jobs.models import Attempt, Task

POLL_INTERVAL_SECONDS = 0.05
_sink = PostgresMetricSink()


@dataclass(frozen=True)
class BenchmarkConfig:
    total_requests: int = 8
    concurrency: int = 2
    prompt: str = (
        "Explain how GPU tensor parallelism splits matrix multiplications across devices in 3 concise bullet points."
    )
    max_tokens: int = 96
    temperature: float = 0.2
    stream: bool = False
    timeout_seconds: float = 180.0
    run_name: str | None = None
    experiment_id: str | None = None
    save_to_experiment: bool = True


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def _pct(values: list[float], pct: float) -> float | None:
    return round(_percentile(values, pct), 2) if values else None


def summarize_benchmark_samples(samples: list[dict[str, Any]], *, duration_seconds: float) -> dict[str, Any]:
    """Compute aggregate throughput, latency/TTFT/queue-wait percentiles and error rate for a benchmark wave."""
    total = len(samples)
    succeeded = sum(1 for s in samples if s.get("status") == "DONE")
    failed = total - succeeded
    dur = max(1e-4, float(duration_seconds))

    latencies = [float(s["latency_ms"]) for s in samples if _safe_float(s.get("latency_ms")) is not None]
    queue_waits = [float(s["queue_wait_ms"]) for s in samples if _safe_float(s.get("queue_wait_ms")) is not None]
    ttfts = [float(s["ttft_ms"]) for s in samples if _safe_float(s.get("ttft_ms")) is not None]
    tok_s = [float(s["tokens_per_second"]) for s in samples if (_safe_float(s.get("tokens_per_second")) or 0) > 0]
    dec_tok_s = [
        float(s["decode_tokens_per_second"])
        for s in samples
        if (_safe_float(s.get("decode_tokens_per_second")) or 0) > 0
    ]
    itls = [
        float(s["inter_token_latency_ms"])
        for s in samples
        if (_safe_float(s.get("inter_token_latency_ms")) or 0) > 0
    ]
    vrams = [_safe_int(s.get("peak_vram_mb")) for s in samples if _safe_int(s.get("peak_vram_mb")) > 0]

    prompt_tokens = sum(_safe_int(s.get("prompt_tokens")) for s in samples)
    completion_tokens = sum(_safe_int(s.get("completion_tokens")) for s in samples)

    return {
        "total_requests": total,
        "succeeded": succeeded,
        "failed": failed,
        "error_rate": round(failed / total, 4) if total else 0.0,
        "duration_seconds": round(dur, 3),
        "requests_per_second": round(succeeded / dur, 3) if succeeded else 0.0,
        "cluster_tokens_per_second": round(completion_tokens / dur, 2) if completion_tokens else 0.0,
        "avg_tokens_per_second": _avg(tok_s),
        "p50_tokens_per_second": _pct(tok_s, 50.0),
        "peak_tokens_per_second": round(max(tok_s), 2) if tok_s else None,
        "avg_decode_tokens_per_second": _avg(dec_tok_s),
        "ttft_p50_ms": _pct(ttfts, 50.0),
        "ttft_p95_ms": _pct(ttfts, 95.0),
        "ttft_p99_ms": _pct(ttfts, 99.0),
        "latency_p50_ms": _pct(latencies, 50.0),
        "latency_p95_ms": _pct(latencies, 95.0),
        "latency_p99_ms": _pct(latencies, 99.0),
        "queue_wait_p50_ms": _pct(queue_waits, 50.0),
        "queue_wait_p95_ms": _pct(queue_waits, 95.0),
        "avg_inter_token_latency_ms": _avg(itls),
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "peak_vram_mb": max(vrams) if vrams else None,
    }


def _format_gpu_label(server: Server) -> str:
    raw = getattr(server, "gpu", None)
    if isinstance(raw, list) and raw:
        names = [str(g.get("name") or "").strip() for g in raw if isinstance(g, dict) and g.get("name")]
        if names:
            unique = list(dict.fromkeys(names))
            return f"{len(names)}× {unique[0]}" if len(unique) == 1 and len(names) > 1 else ", ".join(unique)
    return "CPU / Unknown GPU"


def _format_hardware_group(node_gpus: list[dict[str, Any]], compute_pools: list[str], is_cross_pool: bool) -> str:
    nodes_summary = " + ".join(f"{entry['node']} ({entry['gpu']})" for entry in node_gpus)
    if is_cross_pool:
        return f"Cross-Pool → {nodes_summary}"
    if len(compute_pools) == 1:
        return f"Pool: {compute_pools[0]} → {nodes_summary}"
    return nodes_summary


def _collect_endpoint_hardware(db: Session, endpoint: InferenceEndpoint) -> dict[str, Any]:
    """Snapshot live compute pools, nodes and GPU cards executing an endpoint's active replicas."""
    replica_ids = [job.id for job in endpoint_service.active_replicas(endpoint)]
    if not replica_ids:
        return {}
    rows = (
        db.query(Attempt.server_id)
        .join(Task, Task.id == Attempt.task_id)
        .filter(Task.job_id.in_(replica_ids), Attempt.status.in_(list(ATTEMPT_ACTIVE)), Attempt.server_id.isnot(None))
        .distinct()
        .all()
    )
    server_ids = sorted({int(r[0]) for r in rows if r[0] is not None})
    if not server_ids:
        return {}
    servers = (
        db.query(Server)
        .options(joinedload(Server.pool))
        .filter(Server.id.in_(server_ids))
        .order_by(Server.name.asc())
        .all()
    )
    node_gpus = [
        {
            "node": s.name,
            "gpu": _format_gpu_label(s),
            "pool_id": s.pool_id,
            "pool_name": s.pool.name if s.pool is not None else None,
        }
        for s in servers
    ]
    executor_nodes = [entry["node"] for entry in node_gpus]
    gpu_cards = list(dict.fromkeys(entry["gpu"] for entry in node_gpus))
    compute_pools = list(dict.fromkeys(entry["pool_name"] for entry in node_gpus if entry["pool_name"]))
    has_unpooled = any(not entry["pool_name"] for entry in node_gpus)
    is_cross_pool = len(compute_pools) > 1 or (len(compute_pools) == 1 and has_unpooled and len(node_gpus) > 1)
    return {
        "executor_nodes": executor_nodes,
        "gpu_cards": gpu_cards,
        "compute_pools": compute_pools,
        "is_cross_pool": is_cross_pool,
        "node_gpus": node_gpus,
        "hardware_group": _format_hardware_group(node_gpus, compute_pools, is_cross_pool),
    }


def _build_benchmark_manifest(params: dict[str, Any]) -> dict[str, Any]:
    runtime = str(params.get("runtime") or "simple-transformers")
    canonical = json.dumps(
        {
            "runtime": runtime,
            "ai_model_id": params.get("ai_model_id"),
            "quantization": params.get("quantization"),
            "sharding_strategy": params.get("sharding_strategy"),
            "nodes": params.get("nodes"),
            "parallel_slots": params.get("parallel_slots"),
            "context_length": params.get("context_length"),
            "kv_cache_quant": params.get("kv_cache_quant"),
            "draft_ai_model_id": params.get("draft_ai_model_id"),
            "draft_max": params.get("draft_max"),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return RunManifest(
        git_sha="benchmark",
        image_digest=f"xgpu-serving/{runtime}@sha256:{digest}",
        lockfile_digest=f"sha256:{digest}",
        framework=runtime,
        cuda_version="auto",
        driver_version="auto",
        params=dict(params),
    ).to_dict()


def create_benchmark_run(
    db: Session,
    *,
    endpoint: InferenceEndpoint,
    user_id: int | None,
    config: BenchmarkConfig,
) -> tuple[str | None, str | None]:
    """Create a persistent ExperimentRun for a benchmark wave when save_to_experiment is enabled."""
    if not config.save_to_experiment:
        return None, None

    exp: Experiment | None = None
    if config.experiment_id:
        exp = db.get(Experiment, config.experiment_id)
    elif endpoint.project_id is not None:
        exp = ensure_experiment(
            db,
            project_id=int(endpoint.project_id),
            user_id=user_id,
            name="inference-benchmarks",
            description="Automated inference throughput, latency and stress-test benchmark runs.",
            tags=["benchmark", "stress-test", "serving"],
        )
    if exp is None:
        return None, None

    ep_params = dict(endpoint.params or {})
    sharding = str(ep_params.get("sharding_strategy") or "none")
    run_name = (
        config.run_name.strip()
        if config.run_name and config.run_name.strip()
        else f"{endpoint.name}-c{config.concurrency}-n{config.total_requests}"
    )[:128]
    tags = list(dict.fromkeys(["benchmark", "stress-test", sharding, f"c{config.concurrency}"]))
    hardware = _collect_endpoint_hardware(db, endpoint)
    params: dict[str, Any] = {
        "endpoint_id": endpoint.id,
        "endpoint_name": endpoint.name,
        "ai_model_id": ep_params.get("ai_model_id"),
        "runtime": ep_params.get("runtime", "simple-transformers"),
        "quantization": ep_params.get("quantization", "auto"),
        "sharding_strategy": sharding,
        "nodes": int(ep_params.get("nodes") or 1),
        "concurrency": config.concurrency,
        "total_requests": config.total_requests,
        "max_tokens": config.max_tokens,
        "stream": config.stream,
        **hardware,
    }
    for opt_key in ("parallel_slots", "context_length", "kv_cache_quant", "compile_model", "draft_ai_model_id", "draft_max"):
        if ep_params.get(opt_key) is not None:
            params[opt_key] = ep_params[opt_key]
    run = ExperimentRun(
        experiment_id=exp.id,
        project_id=exp.project_id,
        user_id=user_id,
        name=run_name,
        status="RUNNING",
        tags=tags,
        params=params,
        summary_metrics={"completed_requests": 0, "total_requests": config.total_requests},
        manifest=_build_benchmark_manifest(params),
    )
    db.add(run)
    db.flush()
    return exp.id, run.id


def _sample_to_metric_points(step: int, sample: dict[str, Any]) -> list[MetricPoint]:
    mapping = (
        ("tokens_per_second", sample.get("tokens_per_second")),
        ("decode_tokens_per_second", sample.get("decode_tokens_per_second")),
        ("latency_ms", sample.get("latency_ms")),
        ("ttft_ms", sample.get("ttft_ms")),
        ("queue_wait_ms", sample.get("queue_wait_ms")),
        ("inter_token_latency_ms", sample.get("inter_token_latency_ms")),
        ("peak_vram_mb", sample.get("peak_vram_mb")),
        ("completion_tokens", sample.get("completion_tokens")),
    )
    points: list[MetricPoint] = []
    for name, raw in mapping:
        val = _safe_float(raw)
        if val is not None and math.isfinite(val):
            points.append(MetricPoint(name=name, step=step, value=val, rank=0))
    return points


def _record_step_in_db(run_id: str | None, step: int, sample: dict[str, Any], total_requests: int) -> None:
    if not run_id:
        return
    with SessionLocal() as db:
        pts = _sample_to_metric_points(step, sample)
        if pts:
            _sink.ingest_batch(db, run_id=run_id, points=pts)
        run = db.get(ExperimentRun, run_id)
        if run is not None:
            summary = dict(run.summary_metrics or {})
            summary["completed_requests"] = int(summary.get("completed_requests", 0)) + 1
            summary["total_requests"] = total_requests
            run.summary_metrics = summary
            run.updated_at = utcnow()
        db.commit()


def _finalize_run_in_db(run_id: str | None, summary: dict[str, Any], *, endpoint_id: str | None = None) -> None:
    if not run_id:
        return
    with SessionLocal() as db:
        run = db.get(ExperimentRun, run_id)
        if run is None:
            return
        if endpoint_id and not (run.params or {}).get("executor_nodes"):
            ep = db.get(InferenceEndpoint, endpoint_id)
            if ep is not None:
                hw = _collect_endpoint_hardware(db, ep)
                if hw:
                    merged_params = {**(run.params or {}), **hw}
                    run.params = merged_params
                    if isinstance(run.manifest, dict):
                        run.manifest = {**run.manifest, "params": merged_params}
        numeric_summary = {
            k: v
            for k, v in summary.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        }
        run.summary_metrics = numeric_summary
        run.status = "SUCCEEDED" if summary.get("succeeded", 0) > 0 else "FAILED"
        run.updated_at = utcnow()
        db.commit()


def _extract_sample_from_request(
    step: int,
    req_id: str,
    status: str,
    output: Any,
    error: str | None,
    *,
    latency_ms: float,
    queue_wait_ms: float | None,
    ttft_ms: float | None,
) -> dict[str, Any]:
    usage = output.get("usage") if isinstance(output, dict) and isinstance(output.get("usage"), dict) else {}
    timings = output.get("timings") if isinstance(output, dict) and isinstance(output.get("timings"), dict) else {}
    measured_ttft = _safe_float(timings.get("ttft_ms"))
    if measured_ttft is None:
        measured_ttft = ttft_ms
    return {
        "step": step,
        "request_id": req_id,
        "status": status,
        "error": error,
        "latency_ms": round(max(0.0, latency_ms), 2),
        "queue_wait_ms": round(max(0.0, queue_wait_ms), 2) if queue_wait_ms is not None else None,
        "ttft_ms": round(measured_ttft, 2) if measured_ttft is not None else None,
        "prompt_tokens": _safe_int(usage.get("prompt_tokens")),
        "completion_tokens": _safe_int(usage.get("completion_tokens")),
        "tokens_per_second": _safe_float(timings.get("tokens_per_second")),
        "decode_tokens_per_second": _safe_float(timings.get("decode_tokens_per_second")),
        "inter_token_latency_ms": _safe_float(timings.get("inter_token_latency_ms")),
        "peak_vram_mb": _safe_int(timings.get("peak_vram_mb")) or None,
    }


async def _await_streaming_timings(req_id: str, output: Any) -> Any:
    """Wait briefly for the agent's final response JSON to enrich a finalized streaming request."""
    if not (isinstance(output, dict) and "tokens" in output and "timings" not in output):
        return output
    for _ in range(12):
        await asyncio.sleep(POLL_INTERVAL_SECONDS)
        with SessionLocal() as db:
            refreshed = db.get(EndpointRequest, req_id)
            if refreshed is not None and isinstance(refreshed.output, dict) and "timings" in refreshed.output:
                return refreshed.output
    return output


async def _run_single_request(
    endpoint_id: str,
    step: int,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    submitted_at = time.perf_counter()
    req_payload = {
        "prompt": config.prompt,
        "messages": [{"role": "user", "content": config.prompt}],
        "max_tokens": config.max_tokens,
        "max_new_tokens": config.max_tokens,
        "temperature": config.temperature,
        "stream": config.stream,
    }
    with SessionLocal() as db:
        ep = db.get(InferenceEndpoint, endpoint_id)
        if ep is None:
            return _extract_sample_from_request(
                step, "", "FAILED", None, "Endpoint deleted", latency_ms=0.0, queue_wait_ms=None, ttft_ms=None
            )
        ep_req = endpoint_service.submit_request(db, ep, req_payload, utcnow())
        db.commit()
        req_id = ep_req.id

    deadline = time.monotonic() + config.timeout_seconds
    queue_wait_ms: float | None = None
    ttft_ms: float | None = None

    while True:
        with SessionLocal() as db:
            row = db.get(EndpointRequest, req_id)
            if row is None:
                return _extract_sample_from_request(
                    step,
                    req_id,
                    "FAILED",
                    None,
                    "Request disappeared",
                    latency_ms=(time.perf_counter() - submitted_at) * 1000.0,
                    queue_wait_ms=queue_wait_ms,
                    ttft_ms=ttft_ms,
                )
            status = row.status
            chunks_len = len(row.stream_chunks or ())
            output = row.output
            error = row.error

        now_s = time.perf_counter()
        if queue_wait_ms is None and status != RequestStatus.PENDING:
            queue_wait_ms = (now_s - submitted_at) * 1000.0
        if ttft_ms is None and chunks_len > 0:
            ttft_ms = (now_s - submitted_at) * 1000.0

        if status not in REQUEST_OPEN:
            if status == RequestStatus.DONE:
                output = await _await_streaming_timings(req_id, output)
            return _extract_sample_from_request(
                step,
                req_id,
                status.value,
                output,
                error,
                latency_ms=(now_s - submitted_at) * 1000.0,
                queue_wait_ms=queue_wait_ms,
                ttft_ms=ttft_ms,
            )

        if time.monotonic() >= deadline:
            with SessionLocal() as db:
                endpoint_service.cancel_request(db, req_id, utcnow())
                db.commit()
            return _extract_sample_from_request(
                step,
                req_id,
                "FAILED",
                None,
                f"Benchmark request timed out after {config.timeout_seconds:.0f}s",
                latency_ms=(time.perf_counter() - submitted_at) * 1000.0,
                queue_wait_ms=queue_wait_ms,
                ttft_ms=ttft_ms,
            )

        await asyncio.sleep(POLL_INTERVAL_SECONDS)


async def execute_endpoint_benchmark(
    *,
    endpoint_id: str,
    config: BenchmarkConfig,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute a bounded-concurrency stress test wave against an inference endpoint."""
    sem = asyncio.Semaphore(max(1, config.concurrency))
    started_at = time.perf_counter()
    samples: list[dict[str, Any]] = []

    async def _worker(step: int) -> dict[str, Any]:
        async with sem:
            sample = await _run_single_request(endpoint_id, step, config)
            _record_step_in_db(run_id, step, sample, config.total_requests)
            return sample

    tasks = [asyncio.create_task(_worker(i)) for i in range(1, config.total_requests + 1)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for idx, res in enumerate(results, start=1):
        if isinstance(res, Exception):
            samples.append(
                _extract_sample_from_request(
                    idx,
                    "",
                    "FAILED",
                    None,
                    f"{type(res).__name__}: {res}",
                    latency_ms=0.0,
                    queue_wait_ms=None,
                    ttft_ms=None,
                )
            )
        else:
            samples.append(res)

    samples.sort(key=lambda s: int(s.get("step", 0)))
    duration_seconds = max(1e-4, time.perf_counter() - started_at)
    summary = summarize_benchmark_samples(samples, duration_seconds=duration_seconds)
    _finalize_run_in_db(run_id, summary, endpoint_id=endpoint_id)
    return {"summary": summary, "requests": samples}
