"""Advanced GPU scheduling: sharing, bin packing, topology-aware gangs and fairshare borrowing."""

from __future__ import annotations

import pytest
from xgpu.scheduling.advanced import (
    FairshareBorrowingScheduler,
    GpuHardwareCaps,
    GpuSharingProfile,
    NodeTopology,
    PackingNode,
    PackingStrategy,
    QueuedTeamJob,
    TeamQueueConfig,
    TopologyRequirement,
    admit_gpu_sharing,
    fragmentation_ratio,
    select_packed_node,
    select_topology_gang,
)


def test_sharing_packing_topology_and_fairshare_borrowing() -> None:
    # R03: MIG allowed on A100 with hardware memory isolation, rejected on RTX 4090
    a100 = GpuHardwareCaps("A100-80GB", 81920, supports_mig=True)
    rtx4090 = GpuHardwareCaps("RTX 4090", 24576, supports_mig=False)
    mig = admit_gpu_sharing(caps=a100, profile=GpuSharingProfile.MIG, requested_slices=1, total_slices=4)
    assert mig.hardware_memory_isolation is True and mig.billing_fraction == 0.25
    with pytest.raises(ValueError, match="MIG"):
        admit_gpu_sharing(caps=rtx4090, profile=GpuSharingProfile.MIG, requested_slices=1, total_slices=2)
    ts = admit_gpu_sharing(caps=rtx4090, profile=GpuSharingProfile.TIME_SHARING, requested_slices=1, total_slices=2)
    assert ts.hardware_memory_isolation is False and ts.billing_fraction == 0.5

    # R04: Gang never split across fabric domains or mismatched drivers
    nodes = [
        NodeTopology("n1", "ib-1", True, True, 2, "550.54", "12.4", free_gpus=8),
        NodeTopology("n2", "ib-2", True, True, 2, "550.54", "12.4", free_gpus=8),
        NodeTopology("n3", "ib-1", True, True, 2, "550.54", "12.4", free_gpus=8),
    ]
    gang = select_topology_gang(nodes, TopologyRequirement(nodes_needed=2, gpus_per_node=8, require_same_fabric=True))
    assert [n.node_id for n in gang] == ["n1", "n3"]

    # R05: BINPACK packs small 1-GPU job onto partially used node, preserving intact 8-GPU node
    pnodes = [
        PackingNode("full-8gpu", total_gpus=8, free_gpus=8, vram_mb_per_gpu=81920, reserved_for_large_gang=True),
        PackingNode("partial-2gpu", total_gpus=8, free_gpus=2, vram_mb_per_gpu=81920),
    ]
    chosen = select_packed_node(pnodes, gpus_requested=1, min_vram_mb=16384, strategy=PackingStrategy.BINPACK)
    assert chosen is not None and chosen.node_id == "partial-2gpu"
    assert fragmentation_ratio(pnodes, large_gang_size=8) == pytest.approx(0.2)

    # S01: Team B borrows idle GPUs when Team A is quiet; when Team A arrives, Team A reclaims its guaranteed share!
    fs = FairshareBorrowingScheduler(total_cluster_gpus=8)
    fs.register_team(TeamQueueConfig(project_id=1, guaranteed_gpus=4, weight=1.0))
    fs.register_team(TeamQueueConfig(project_id=2, guaranteed_gpus=4, weight=1.0))

    p1 = fs.schedule_pass([QueuedTeamJob("b1", 2, 4), QueuedTeamJob("b2", 2, 4)])
    assert p1["admitted"] == ["b1", "b2"] and p1["free_gpus"] == 0
    # Team A submits 4-GPU job within its guaranteed share -> reclaims Team B's borrowed job b2!
    p2 = fs.schedule_pass([QueuedTeamJob("a1", 1, 4)])
    assert p2["reclaimed"] == ["b2"] and p2["admitted"] == ["a1"]
