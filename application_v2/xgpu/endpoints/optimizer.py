"""Auto-Optimizer & GPU Profiler for Serving Endpoints.

Inspects an AI model's format/size/architecture together with visible ONLINE GPU nodes
(and optional ComputePool) to compute an optimal, explainable serving configuration:
- Best runtime (`llama-cpp` for GGUF vs `simple-transformers` for safetensors/PyTorch)
- Quantization & KV-cache quantization (`q8_0` / `q4_0` / `f16`)
- Single-GPU vs multi-host sharding (`pipeline` capacity-weighted for heterogeneous GPUs,
  `tensor` for homogeneous GPUs)
- Speculative Decoding draft model discovery from the user's catalog
- Per-node VRAM budget breakdown and expected throughput speedup
"""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.authz.policy import AI_MODELS, SERVERS, can_read, visible
from xgpu.catalog.models import AiModel
from xgpu.compute.models import ComputePool, Server, ServerStatus
from xgpu.errors import InvalidInputError, NotFoundError
from xgpu.storage.base import Storage
from xgpu.workloads.sharding import DEFAULT_VRAM_RESERVE_MB, HETEROGENEOUS_VRAM_RATIO

_GGUF_QUANT_RE = re.compile(r"(q[2-8]_[0k](?:_[sml])?|iq[1-4]_[a-z]+|f16|bf16)", re.IGNORECASE)
_PARAM_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)


def _gpu_vram_mb(server: Server) -> tuple[int, str, int]:
    """Return ``(total_vram_mb, gpu_label, gpu_count)`` for a compute node."""
    gpus = server.gpu if isinstance(server.gpu, list) else []
    total = 0
    names: list[str] = []
    for g in gpus:
        if not isinstance(g, dict):
            continue
        mem = g.get("memory") or g.get("memory_mb") or g.get("vram_mb") or 0
        try:
            total += int(float(mem))
        except (TypeError, ValueError):
            pass
        name = str(g.get("name") or "").strip()
        if name:
            names.append(name)
    label = f"{len(names)}× {names[0]}" if len(names) > 1 else (names[0] if names else "CPU only")
    return total, label, len(gpus)


def _estimate_mb_from_name(name: str, is_gguf: bool) -> int:
    m = _PARAM_SIZE_RE.search(name or "")
    if not m:
        return 512
    billions = float(m.group(1))
    mb_per_b = 700.0 if is_gguf else 2000.0
    return max(128, int(round(billions * mb_per_b)))


def _infer_model_files_info(storage: Storage, model: AiModel) -> dict[str, Any]:
    sizes = storage.sizes(model.path) if model.path else {}
    total_bytes = sum(sizes.values())
    gguf_files = sorted(k for k in sizes if k.lower().endswith(".gguf"))
    safetensor_files = sorted(k for k in sizes if k.lower().endswith(".safetensors"))
    is_gguf = bool(gguf_files) or "gguf" in (model.name or "").lower()
    quant_hint = None
    for candidate in gguf_files or [model.name or ""]:
        m = _GGUF_QUANT_RE.search(candidate)
        if m:
            quant_hint = m.group(1).upper()
            break
    total_mb = (
        max(64, int(round(total_bytes / (1024 * 1024))))
        if total_bytes >= 16 * 1024 * 1024
        else _estimate_mb_from_name(model.name or "", is_gguf)
    )
    return {
        "total_bytes": total_bytes,
        "total_mb": total_mb,
        "is_gguf": is_gguf,
        "gguf_count": len(gguf_files),
        "safetensors_count": len(safetensor_files),
        "quant_hint": quant_hint,
    }


def _find_draft_candidates(
    db: Session,
    principal: Principal,
    storage: Storage,
    target_model: AiModel,
    target_mb: int,
) -> list[dict[str, Any]]:
    if target_mb <= 0:
        return []
    candidates: list[dict[str, Any]] = []
    target_tokens = {tok for tok in re.split(r"[^a-z0-9]+", (target_model.name or "").lower()) if len(tok) >= 3}
    all_models = visible(db, principal, AI_MODELS).filter(AiModel.id != target_model.id).all()
    for m in all_models:
        if (m.architecture or "OTHER") not in ("LLM", "VLM", "OTHER"):
            continue
        if "gguf" not in (m.name or "").lower():
            continue
        size_b = sum(storage.sizes(m.path).values()) if m.path else 0
        size_mb = (
            round(size_b / (1024 * 1024), 1)
            if size_b >= 16 * 1024 * 1024
            else float(_estimate_mb_from_name(m.name or "", True))
        )
        if size_mb <= 0 or size_mb > target_mb * 0.55:
            continue
        m_tokens = {tok for tok in re.split(r"[^a-z0-9]+", (m.name or "").lower()) if len(tok) >= 3}
        family_match = bool((target_tokens & m_tokens) - {"gguf", "instruct", "chat", "quantized", "model"})
        candidates.append(
            {
                "ai_model_id": m.id,
                "name": m.name,
                "size_mb": size_mb,
                "family_match": family_match,
            }
        )
    candidates.sort(key=lambda item: (not item["family_match"], item["size_mb"]))
    return candidates[:3]


def _estimate_kv_cache_mb(weight_mb: int, context_length: int, parallel_slots: int, kv_quant: str) -> int:
    kv_factor = {"f16": 1.0, "q8_0": 0.55, "q4_0": 0.30}.get(kv_quant, 0.55)
    base_per_4k_slot = max(64.0, weight_mb * 0.08)
    return int(round(base_per_4k_slot * (context_length / 4096.0) * max(1, parallel_slots) * kv_factor))


def _serving_task_for_model(model: AiModel) -> str:
    task = (model.task or "").lower()
    arch = (model.architecture or "").upper()
    if task == "feature-extraction" or arch == "EMBEDDING":
        return "embeddings"
    if task in ("image-text-to-text", "image-to-text"):
        return "caption"
    if task == "image-classification":
        return "classification"
    return "text-generation"


def _load_online_gpu_nodes(
    db: Session,
    principal: Principal,
    pool_id: int | None,
) -> tuple[list[dict[str, Any]], str | None]:
    srv_query = visible(db, principal, SERVERS).filter(Server.status == ServerStatus.ONLINE)
    pool_name: str | None = None
    if pool_id is not None:
        pool = db.get(ComputePool, pool_id)
        if pool is None:
            raise NotFoundError("Compute pool not found")
        pool_name = pool.name
        srv_query = srv_query.filter(Server.pool_id == pool_id)

    gpu_nodes: list[dict[str, Any]] = []
    for s in srv_query.all():
        caps = set(s.capabilities or [])
        if caps and "inference-server" not in caps:
            continue
        vram_mb, gpu_label, gpu_count = _gpu_vram_mb(s)
        gpu_nodes.append(
            {
                "server_id": s.id,
                "server_name": s.name,
                "gpu_name": gpu_label,
                "gpu_count": gpu_count,
                "vram_mb": vram_mb,
                "usable_vram_mb": max(0, vram_mb - DEFAULT_VRAM_RESERVE_MB),
                "preferred_subnet": s.preferred_subnet,
                "pool_id": s.pool_id,
            }
        )
    gpu_nodes.sort(key=lambda n: n["vram_mb"], reverse=True)
    return gpu_nodes, pool_name


def _select_runtime_and_quant(
    serving_task: str,
    file_info: dict[str, Any],
    best_usable: int,
    recommendations: list[str],
) -> tuple[str, str, int]:
    weight_mb = file_info["total_mb"]
    if serving_task == "text-generation" and file_info["is_gguf"]:
        recommendations.append(
            f"GGUF weights detected ({file_info['quant_hint'] or 'quantized'}) — using llama-cpp CUDA runtime "
            "with FlashAttention & continuous batching (4–10× faster than PyTorch transformers)."
        )
        return "llama-cpp", "none", int(round(weight_mb * 1.08))

    quantization = "auto"
    effective_weight_mb = int(round(weight_mb * 1.15))
    if serving_task == "text-generation" and best_usable > 0 and weight_mb > best_usable * 0.75:
        quantization = "4bit"
        effective_weight_mb = max(256, int(round(weight_mb * 0.32)))
        recommendations.append(
            "FP16/BF16 safetensors exceed single-GPU comfort budget — enabled 4-bit NF4 quantization (~3.1× VRAM reduction)."
        )
    if serving_task == "text-generation" and not file_info["is_gguf"]:
        recommendations.append(
            "Tip: run a 1-click `model-quantize` job to convert this model to GGUF Q4_K_M and unlock llama-cpp (up to 150–250+ tok/s)."
        )
    return "simple-transformers", quantization, effective_weight_mb


def _plan_multi_host_sharding(
    gpu_nodes: list[dict[str, Any]],
    needed_without_reserve: int,
    total_vram_needed_mb: int,
    recommendations: list[str],
) -> dict[str, Any] | None:
    usable_gpus = [n for n in gpu_nodes if n["usable_vram_mb"] > 256]
    if len(usable_gpus) < 2 or sum(n["usable_vram_mb"] for n in usable_gpus) < needed_without_reserve:
        return None
    chosen: list[dict[str, Any]] = []
    acc = 0
    for node in usable_gpus:
        chosen.append(node)
        acc += node["usable_vram_mb"]
        if acc >= needed_without_reserve:
            break
    vrams = [n["usable_vram_mb"] for n in chosen]
    heterogeneous = (max(vrams) / max(1, min(vrams))) > HETEROGENEOUS_VRAM_RATIO
    nodes_count = len(chosen)
    if heterogeneous:
        weights = [round(v / sum(vrams), 4) for v in vrams]
        weights[-1] = round(1.0 - sum(weights[:-1]), 4)
        recommendations.append(
            f"Model exceeds single GPU ({total_vram_needed_mb} MB > {gpu_nodes[0]['vram_mb']} MB) and GPUs are heterogeneous — "
            f"selected Pipeline Parallelism across {nodes_count} nodes with capacity-weighted split {weights}."
        )
        cfg = {
            "sharding_strategy": "pipeline",
            "nodes": nodes_count,
            "pp_size": nodes_count,
            "tp_size": 1,
            "shard_weights": weights,
            "interconnect": "tcp",
        }
    else:
        recommendations.append(
            f"Model exceeds single GPU and {nodes_count} homogeneous GPUs are online — selected Tensor Parallelism (TP={nodes_count})."
        )
        cfg = {
            "sharding_strategy": "tensor",
            "nodes": nodes_count,
            "pp_size": 1,
            "tp_size": nodes_count,
            "shard_weights": "auto",
            "interconnect": "auto",
        }
    placement = []
    for idx, node in enumerate(chosen):
        share = cfg["shard_weights"][idx] if isinstance(cfg["shard_weights"], list) else round(1.0 / nodes_count, 4)
        placement.append(
            {
                **node,
                "share_pct": round(share * 100.0, 1),
                "estimated_vram_mb": int(round(needed_without_reserve * share)) + DEFAULT_VRAM_RESERVE_MB,
            }
        )
    return {**cfg, "fit_status": "multi_host_sharded", "device": "CUDA", "placement_nodes": placement}


def _plan_placement(
    gpu_nodes: list[dict[str, Any]],
    needed_without_reserve: int,
    total_vram_needed_mb: int,
    recommendations: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    base = {
        "sharding_strategy": "none",
        "nodes": 1,
        "pp_size": 1,
        "tp_size": 1,
        "shard_weights": "auto",
        "interconnect": "auto",
    }
    best_node = gpu_nodes[0] if gpu_nodes else None
    if not best_node or best_node["vram_mb"] == 0:
        warnings.append("No ONLINE GPU nodes with inference-server capability found — falling back to CPU.")
        return {**base, "fit_status": "cpu_offload", "device": "CPU", "placement_nodes": []}

    if needed_without_reserve <= best_node["usable_vram_mb"]:
        return {
            **base,
            "fit_status": "single_gpu",
            "device": "CUDA",
            "placement_nodes": [{**best_node, "share_pct": 100.0, "estimated_vram_mb": total_vram_needed_mb}],
        }

    sharded = _plan_multi_host_sharding(gpu_nodes, needed_without_reserve, total_vram_needed_mb, recommendations)
    if sharded is not None:
        return sharded

    warnings.append(
        f"Estimated VRAM ({total_vram_needed_mb} MB) exceeds combined online GPU capacity "
        f"({sum(n['vram_mb'] for n in gpu_nodes)} MB) — layers will partially offload to host RAM."
    )
    return {
        **base,
        "fit_status": "cpu_offload",
        "device": "CUDA",
        "placement_nodes": [{**best_node, "share_pct": 100.0, "estimated_vram_mb": best_node["vram_mb"]}],
    }


def _speedup_estimate(runtime: str, quantization: str, has_draft: bool) -> dict[str, Any]:
    if runtime == "llama-cpp":
        return {
            "expected_tok_s_range": [90, 240] if has_draft else [60, 180],
            "baseline_tok_s_range": [12, 35],
            "label": "5–8× faster than PyTorch transformers" + (" (+Speculative Decoding)" if has_draft else ""),
        }
    if quantization == "4bit":
        return {
            "expected_tok_s_range": [18, 45],
            "baseline_tok_s_range": [6, 15],
            "label": "2–3× lower VRAM & faster than unquantized CPU-offloaded FP16",
        }
    return {
        "expected_tok_s_range": [20, 60],
        "baseline_tok_s_range": [15, 45],
        "label": "Baseline GPU throughput (convert to GGUF for 5×+ boost)",
    }


def build_optimization_plan(
    db: Session,
    principal: Principal,
    storage: Storage,
    *,
    ai_model_id: int,
    pool_id: int | None = None,
    target_context_length: int = 4096,
    prefer_throughput: bool = True,
) -> dict[str, Any]:
    """Compute an optimal Serving configuration for ``ai_model_id`` on currently visible GPU nodes."""
    model = db.get(AiModel, ai_model_id)
    if model is None or not can_read(db, principal, model, AI_MODELS):
        raise NotFoundError("AI model not found")
    if target_context_length < 512 or target_context_length > 131072:
        raise InvalidInputError("target_context_length must be between 512 and 131072")

    file_info = _infer_model_files_info(storage, model)
    serving_task = _serving_task_for_model(model)
    gpu_nodes, pool_name = _load_online_gpu_nodes(db, principal, pool_id)
    best_usable = gpu_nodes[0]["usable_vram_mb"] if gpu_nodes else 0

    recommendations: list[str] = []
    warnings: list[str] = []
    runtime, quantization, effective_weight_mb = _select_runtime_and_quant(
        serving_task, file_info, best_usable, recommendations
    )

    kv_cache_quant = "q8_0"
    parallel_slots = 4 if prefer_throughput else 2
    kv_mb = _estimate_kv_cache_mb(effective_weight_mb, target_context_length, parallel_slots, kv_cache_quant)
    if best_usable > 0 and (effective_weight_mb + kv_mb) > best_usable:
        kv_cache_quant = "q4_0"
        parallel_slots = 2
        kv_mb = _estimate_kv_cache_mb(effective_weight_mb, target_context_length, parallel_slots, kv_cache_quant)
        recommendations.append("Tight VRAM headroom — switched KV-cache to q4_0 and 2 parallel slots to avoid OOM.")

    needed_without_reserve = effective_weight_mb + kv_mb
    total_vram_needed_mb = needed_without_reserve + DEFAULT_VRAM_RESERVE_MB
    placement = _plan_placement(gpu_nodes, needed_without_reserve, total_vram_needed_mb, recommendations, warnings)

    draft_candidates = (
        _find_draft_candidates(db, principal, storage, model, file_info["total_mb"])
        if (runtime == "llama-cpp" and placement["fit_status"] == "single_gpu")
        else []
    )
    recommended_draft_id: int | None = None
    if draft_candidates and draft_candidates[0]["family_match"]:
        draft = draft_candidates[0]
        if (needed_without_reserve + draft["size_mb"]) <= best_usable:
            recommended_draft_id = draft["ai_model_id"]
            recommendations.append(
                f"Speculative Decoding ready: smaller same-family draft model `{draft['name']}` ({draft['size_mb']} MB) "
                "fits in remaining VRAM (+1.5–2× decode speed)."
            )

    recommended_params: dict[str, Any] = {
        "ai_model_id": model.id,
        "task": serving_task,
        "runtime": runtime,
        "device": placement["device"],
        "quantization": quantization,
        "kv_cache_quant": kv_cache_quant,
        "device_map": "auto",
        "parallel_slots": parallel_slots,
        "context_length": target_context_length,
        "sharding_strategy": placement["sharding_strategy"],
        "nodes": placement["nodes"],
        "pipeline_parallel_size": placement["pp_size"],
        "tensor_parallel_size": placement["tp_size"],
        "shard_weights": placement["shard_weights"],
        "interconnect": placement["interconnect"],
        "allow_heterogeneous": True,
    }
    if recommended_draft_id is not None:
        recommended_params["draft_model_id"] = recommended_draft_id

    return {
        "model": {"id": model.id, "name": model.name, "architecture": model.architecture, "task": model.task, **file_info},
        "pool_id": pool_id,
        "pool_name": pool_name,
        "fit_status": placement["fit_status"],
        "vram_estimate": {
            "weights_mb": effective_weight_mb,
            "kv_cache_mb": kv_mb,
            "cuda_reserve_mb": DEFAULT_VRAM_RESERVE_MB,
            "total_mb": total_vram_needed_mb,
        },
        "recommended_params": recommended_params,
        "placement_nodes": placement["placement_nodes"],
        "draft_candidates": draft_candidates,
        "estimated_speedup": _speedup_estimate(runtime, quantization, recommended_draft_id is not None),
        "recommendations": recommendations,
        "warnings": warnings,
    }
