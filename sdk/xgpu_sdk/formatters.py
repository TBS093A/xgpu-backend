"""Human-readable & Markdown table formatters shared by the XGPU CLI and GitHub Action."""

from __future__ import annotations

from typing import Any


def format_optimize_markdown(plan: dict[str, Any]) -> str:
    model = plan.get("model") or {}
    rec = plan.get("recommended_params") or {}
    vram = plan.get("vram_estimate") or {}
    speedup = plan.get("estimated_speedup") or {}
    nodes = plan.get("placement_nodes") or []

    lines = [
        f"### XGPU Auto-Optimizer Plan — `{model.get('name', 'model')}`",
        "",
        "| Field | Recommendation |",
        "| --- | --- |",
        f"| Fit Status | `{plan.get('fit_status', 'unknown')}` |",
        f"| Runtime | `{rec.get('runtime', '-')}` |",
        f"| Quantization / KV Cache | `{rec.get('quantization', 'none')}` / `{rec.get('kv_cache_quant', '-')}` |",
        f"| Sharding | `{rec.get('sharding_strategy', 'none')}` ({rec.get('nodes', 1)} node(s), weights `{rec.get('shard_weights', 'auto')}`) |",
        f"| Estimated VRAM | `{vram.get('total_mb', 0)} MB` (weights `{vram.get('weights_mb', 0)} MB` + KV `{vram.get('kv_cache_mb', 0)} MB`) |",
        f"| Expected Throughput | `{speedup.get('expected_tok_s_range', [])} tok/s` — {speedup.get('label', '')} |",
    ]
    if nodes:
        lines.extend(["", "**Placement Nodes:**"])
        for node in nodes:
            lines.append(
                f"- `{node.get('server_name')}` ({node.get('gpu_name')}, {node.get('vram_mb')} MB VRAM, share {node.get('weight_pct', 100)}%)"
            )
    recs = plan.get("recommendations") or []
    if recs:
        lines.extend(["", "**Recommendations:**"])
        lines.extend(f"- {item}" for item in recs)
    return "\n".join(lines)


def format_arena_markdown(result: dict[str, Any]) -> str:
    board = result.get("leaderboard") or []
    lines = [
        f"### XGPU Eval Arena — `{result.get('name', 'Arena')}` (rubric: `{result.get('rubric', 'general')}`)",
        "",
        "| Rank | Endpoint | Avg Score | Avg Latency (ms) | Avg tok/s | Pass Rate |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in board:
        score = row.get("avg_score")
        score_str = f"{score:.2f}" if isinstance(score, (int, float)) else "-"
        lat = row.get("avg_latency_ms")
        lat_str = f"{lat:.0f}" if isinstance(lat, (int, float)) else "-"
        tps = row.get("avg_tokens_per_second")
        tps_str = f"{tps:.1f}" if isinstance(tps, (int, float)) else "-"
        pr = row.get("pass_rate")
        pr_str = f"{pr * 100:.0f}%" if isinstance(pr, (int, float)) else "-"
        lines.append(
            f"| {row.get('rank', '-')} | `{row.get('endpoint_name', row.get('endpoint_id'))}` | {score_str} | {lat_str} | {tps_str} | {pr_str} |"
        )
    exp_id = result.get("experiment_id")
    if exp_id is not None:
        lines.extend(["", f"Logged automatically to Experiment `#{exp_id}`."])
    return "\n".join(lines)


def format_job_markdown(job: dict[str, Any]) -> str:
    lines = [
        f"### XGPU Job `{job.get('id', '?')}`",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Workload | `{job.get('workload_type', '-')}` |",
        f"| Status | `{job.get('status', '-')}` |",
        f"| Progress | `{round(float(job.get('progress') or 0) * 100, 1)}%` |",
    ]
    if job.get("error"):
        lines.append(f"| Error | `{job['error']}` |")
    return "\n".join(lines)


def format_status_text(
    me: dict[str, Any],
    nodes: list[dict[str, Any]],
    endpoints: list[dict[str, Any]],
    storage: dict[str, Any] | None = None,
) -> str:
    online = sum(1 for n in nodes if str(n.get("status", "")).upper() == "ONLINE")
    active_eps = sum(1 for e in endpoints if str(e.get("status", "")).upper() in ("READY", "RUNNING", "SCALING"))
    lines = [
        f"User:      {me.get('username') or me.get('email') or me.get('id')}",
        f"GPU Nodes: {online}/{len(nodes)} ONLINE",
        f"Endpoints: {active_eps}/{len(endpoints)} active",
    ]
    if isinstance(storage, dict):
        used_mb = round(float(storage.get("total_bytes") or 0) / (1024 * 1024), 1)
        lines.append(f"Storage:   {used_mb} MB tracked")
    return "\n".join(lines)
