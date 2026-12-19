"""Pure capacity-aware model sharding planner for multi-node distributed inference (Stage 9).

Shared single source of truth for Pipeline Parallelism (layer-wise split across heterogeneous
hosts), Tensor Parallelism (intra-layer split across homogeneous low-latency hosts), and
Hybrid TP x PP plans. Pure Python (no ORM/HTTP imports) so it is unit-testable and reusable
across workload validation, assignment building, and placement diagnostics.
"""

from __future__ import annotations

import enum
import json
import re
import zlib
from dataclasses import dataclass
from typing import Any

from xgpu.workloads.base import WorkloadError

# Dedicated port range for inference-server gang RPC / rendezvous (distinct from DDP 29500..29999)
SERVING_BASE_PORT, SERVING_PORTS = 29_000, 500
# Reserve VRAM per GPU for CUDA context, activations, and KV cache headroom
DEFAULT_VRAM_RESERVE_MB = 640
# Threshold above which GPU VRAM mismatch is flagged as heterogeneous for Tensor Parallelism
HETEROGENEOUS_VRAM_RATIO = 1.25

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")


class ShardingStrategy(str, enum.Enum):
    NONE = "none"
    PIPELINE = "pipeline"
    TENSOR = "tensor"
    HYBRID = "hybrid"


class InterconnectKind(str, enum.Enum):
    AUTO = "auto"
    TCP = "tcp"
    NCCL = "nccl"


@dataclass(frozen=True)
class PeerCapacity:
    rank: int
    server_id: int
    server_name: str
    address: str | None
    gpu_memory_mb: int
    gpu_count: int = 1
    gpu_name: str = ""
    ram_mb: int = 0


@dataclass(frozen=True)
class ShardAssignment:
    rank: int
    server_id: int
    server_name: str
    address: str
    port: int
    share_pct: float
    layer_start: int | None
    layer_end: int | None
    tp_rank: int
    pp_rank: int
    gpu_memory_mb: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "server_id": self.server_id,
            "server_name": self.server_name,
            "address": self.address,
            "port": self.port,
            "share_pct": round(self.share_pct, 4),
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "tp_rank": self.tp_rank,
            "pp_rank": self.pp_rank,
            "gpu_memory_mb": self.gpu_memory_mb,
        }


@dataclass(frozen=True)
class ShardPlan:
    strategy: str
    world_size: int
    pp_size: int
    tp_size: int
    master_address: str
    master_port: int
    interconnect: str
    num_layers: int | None
    shards: tuple[ShardAssignment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "world_size": self.world_size,
            "pp_size": self.pp_size,
            "tp_size": self.tp_size,
            "master_address": self.master_address,
            "master_port": self.master_port,
            "interconnect": self.interconnect,
            "num_layers": self.num_layers,
            "shards": [s.to_dict() for s in self.shards],
        }


def serving_gang_port(job_id: str) -> int:
    return SERVING_BASE_PORT + zlib.crc32(job_id.encode()) % SERVING_PORTS


def _parse_ram_mb(raw_ram: Any) -> int:
    if isinstance(raw_ram, (int, float)):
        return max(0, int(raw_ram))
    text = str(raw_ram or "").strip().upper()
    if not text:
        return 0
    scale = 1024 if text.endswith(("GB", "GIB")) else 1
    try:
        return max(0, int(float(re.sub(r"[A-Z]+$", "", text)) * scale))
    except ValueError:
        return 0


def peer_capacities_from_peers(peers: tuple[Any, ...]) -> list[PeerCapacity]:
    """Extract sorted ``PeerCapacity`` records from ``AssignmentContext.peers``."""
    out: list[PeerCapacity] = []
    for peer in sorted(peers, key=lambda p: p.task.rank):
        srv = peer.server
        gpus = list(getattr(srv, "gpu", None) or [])
        max_mem = max((int(g.get("memory") or 0) for g in gpus if isinstance(g, dict)), default=0)
        gpu_name = str(gpus[0].get("name") or "") if gpus and isinstance(gpus[0], dict) else ""
        out.append(
            PeerCapacity(
                rank=int(peer.task.rank),
                server_id=int(srv.id),
                server_name=str(getattr(srv, "name", f"server-{srv.id}")),
                address=getattr(srv, "address", None),
                gpu_memory_mb=max_mem,
                gpu_count=max(1, len(gpus)) if gpus else 0,
                gpu_name=gpu_name,
                ram_mb=_parse_ram_mb(getattr(srv, "ram", None)),
            )
        )
    return out


def compute_shard_weights(
    peers: list[PeerCapacity],
    *,
    strategy: ShardingStrategy,
    requested_weights: str | list[float] = "auto",
    device: str = "CUDA",
    gpu_memory_utilization: float = 0.90,
) -> list[float]:
    """Return normalized positive capacity weights (sum == 1.0) for every rank in ``peers``."""
    n = len(peers)
    if n == 0:
        raise WorkloadError("Distributed inference requires at least one peer")
    if strategy == ShardingStrategy.TENSOR:
        return [1.0 / n] * n
    if isinstance(requested_weights, list):
        if len(requested_weights) != n:
            raise WorkloadError(
                f"shard_weights length ({len(requested_weights)}) must match nodes ({n})",
                status_code=422,
            )
        if any(w <= 0 for w in requested_weights):
            raise WorkloadError("All shard_weights entries must be strictly positive", status_code=422)
        total = float(sum(requested_weights))
        return [float(w) / total for w in requested_weights]

    scores: list[float] = []
    for peer in peers:
        if device == "CUDA" and peer.gpu_memory_mb > 0:
            usable = max(256.0, peer.gpu_memory_mb * gpu_memory_utilization - DEFAULT_VRAM_RESERVE_MB)
        else:
            usable = max(512.0, float(peer.ram_mb or 4096))
        scores.append(usable)
    total = sum(scores)
    return [s / total for s in scores]


def partition_layers(num_layers: int, weights: list[float]) -> list[tuple[int, int]]:
    """Partition ``num_layers`` into contiguous ``[start, end)`` slices proportional to ``weights``.

    Uses Hamilton largest-remainder apportionment and guarantees at least 1 layer per stage
    whenever ``num_layers >= len(weights)``.
    """
    n = len(weights)
    if n == 0 or num_layers <= 0:
        return []
    total_w = sum(weights)
    norm = [w / total_w for w in weights]
    if num_layers < n:
        counts = [1 if i < num_layers else 0 for i in range(n)]
    else:
        exact = [num_layers * w for w in norm]
        counts = [max(1, int(x)) for x in exact]
        diff = num_layers - sum(counts)
        if diff > 0:
            remainders = sorted(range(n), key=lambda i: (-(exact[i] - int(exact[i])), i))
            for i in remainders[:diff]:
                counts[i] += 1
        elif diff < 0:
            # Trim excess from largest counts (>1) with smallest fractional remainders
            excess = -diff
            while excess > 0:
                reducible = [i for i in range(n) if counts[i] > 1]
                if not reducible:
                    break
                victim = max(reducible, key=lambda i: (counts[i] - exact[i], counts[i], -i))
                counts[victim] -= 1
                excess -= 1
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for c in counts:
        ranges.append((cursor, cursor + c))
        cursor += c
    return ranges


def _validate_tensor_homogeneity(peers: list[PeerCapacity], *, allow_heterogeneous: bool) -> None:
    if allow_heterogeneous:
        return
    mems = [p.gpu_memory_mb for p in peers if p.gpu_memory_mb > 0]
    if len(mems) >= 2 and max(mems) / max(1, min(mems)) > HETEROGENEOUS_VRAM_RATIO:
        raise WorkloadError(
            f"Tensor parallelism requires homogeneous GPUs (found VRAM range {min(mems)}..{max(mems)} MB); "
            "use sharding_strategy='pipeline' for heterogeneous hosts or set allow_heterogeneous=True",
            status_code=422,
        )


def _resolve_interconnect(requested: InterconnectKind, strategy: ShardingStrategy) -> str:
    if requested != InterconnectKind.AUTO:
        return requested.value
    if strategy == ShardingStrategy.PIPELINE:
        return InterconnectKind.TCP.value
    return InterconnectKind.NCCL.value


def build_shard_plan(
    *,
    job_id: str,
    peers: list[PeerCapacity],
    strategy: ShardingStrategy,
    pp_size: int,
    tp_size: int,
    requested_weights: str | list[float] = "auto",
    device: str = "CUDA",
    gpu_memory_utilization: float = 0.90,
    allow_heterogeneous: bool = True,
    interconnect: InterconnectKind = InterconnectKind.AUTO,
    num_layers: int | None = None,
) -> ShardPlan:
    """Build the deterministic per-host ``ShardPlan`` shared by all ranks of a replica gang."""
    ordered = sorted(peers, key=lambda p: p.rank)
    if len(ordered) < 2:
        raise WorkloadError("Multi-node sharding requires at least 2 gang peers")
    for peer in ordered:
        if not peer.address:
            raise WorkloadError(
                f"Gang peer rank {peer.rank} ({peer.server_name}) has no XGPU_ADDRESS announced"
            )
    if strategy == ShardingStrategy.TENSOR:
        _validate_tensor_homogeneity(ordered, allow_heterogeneous=allow_heterogeneous)

    base_port = serving_gang_port(job_id)
    weights = compute_shard_weights(
        ordered,
        strategy=strategy,
        requested_weights=requested_weights,
        device=device,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    stage_ranges: list[tuple[int, int]] | None = None
    if strategy == ShardingStrategy.PIPELINE and num_layers:
        stage_ranges = partition_layers(num_layers, weights)

    shards: list[ShardAssignment] = []
    for idx, peer in enumerate(ordered):
        layer_start = stage_ranges[idx][0] if stage_ranges else None
        layer_end = stage_ranges[idx][1] if stage_ranges else None
        pp_rank = idx if strategy == ShardingStrategy.PIPELINE else (idx // max(1, tp_size))
        tp_rank = 0 if strategy == ShardingStrategy.PIPELINE else (idx % max(1, tp_size))
        shards.append(
            ShardAssignment(
                rank=peer.rank,
                server_id=peer.server_id,
                server_name=peer.server_name,
                address=peer.address or "",
                port=base_port + peer.rank,
                share_pct=weights[idx],
                layer_start=layer_start,
                layer_end=layer_end,
                tp_rank=tp_rank,
                pp_rank=pp_rank,
                gpu_memory_mb=peer.gpu_memory_mb,
            )
        )

    return ShardPlan(
        strategy=strategy.value,
        world_size=len(ordered),
        pp_size=pp_size,
        tp_size=tp_size,
        master_address=ordered[0].address or "",
        master_port=base_port,
        interconnect=_resolve_interconnect(interconnect, strategy),
        num_layers=num_layers,
        shards=tuple(shards),
    )


def read_model_architecture_info(storage: Any, model_prefix: str, model_files: list[str]) -> dict[str, Any]:
    """Inspect ``config.json`` and optional ``model.safetensors.index.json`` at submission time."""
    info: dict[str, Any] = {}
    if "config.json" in model_files:
        try:
            cfg = json.loads(storage.read(model_prefix + "config.json").decode("utf-8"))
            text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            n_layers = text_cfg.get("num_hidden_layers") or text_cfg.get("n_layer")
            if isinstance(n_layers, int) and n_layers > 0:
                info["num_layers"] = n_layers
        except Exception:
            pass
    if "model.safetensors.index.json" in model_files:
        try:
            idx = json.loads(storage.read(model_prefix + "model.safetensors.index.json").decode("utf-8"))
            if isinstance(idx.get("weight_map"), dict):
                info["weight_map"] = idx["weight_map"]
        except Exception:
            pass
    return info


def select_shard_files(
    model_files: list[str],
    weight_map: dict[str, str] | None,
    *,
    rank: int,
    world_size: int,
    layer_start: int | None,
    layer_end: int | None,
) -> list[str]:
    """Filter multi-file safetensors shards so each pipeline stage downloads only its weights."""
    if not weight_map or layer_start is None or layer_end is None:
        return list(model_files)
    needed_shards: set[str] = set()
    for tensor_name, shard_file in weight_map.items():
        match = _LAYER_INDEX_RE.search(tensor_name)
        if match:
            layer_idx = int(match.group(1))
            if layer_start <= layer_idx < layer_end:
                needed_shards.add(shard_file)
            continue
        low = tensor_name.lower()
        if rank == 0 and ("embed" in low or "rotary" in low):
            needed_shards.add(shard_file)
        if rank == world_size - 1 and ("lm_head" in low or "norm" in low or "embed_tokens" in low):
            needed_shards.add(shard_file)
    if not needed_shards:
        return list(model_files)
    all_weight_shards = set(weight_map.values())
    return [f for f in model_files if f not in all_weight_shards or f in needed_shards]
