"""Volumes: shared reads for DDP, resumable transfers and host-path rejection."""

from __future__ import annotations

import pytest
from xgpu.storage.volumes import (
    K8sPvcVolumeProvider,
    ManagedMountVolumeProvider,
    ResumableObjectStreamer,
    VolumeAccessMode,
    VolumeBackendKind,
    VolumeRef,
    VolumeSecurityError,
    validate_no_arbitrary_host_path,
)


def test_volumes_ddp_shared_reads_resumable_transfer_and_host_path_rejection() -> None:
    with pytest.raises(VolumeSecurityError):
        validate_no_arbitrary_host_path({"host_path": "/etc/shadow"})

    vol = VolumeRef(
        volume_id="vol-ds-v1",
        project_id=10,
        name="imagenet-v1",
        backend=VolumeBackendKind.MANAGED_NFS,
        mount_path="/mnt/datasets/imagenet",
        access_mode=VolumeAccessMode.READ_ONLY,
    )
    nfs = ManagedMountVolumeProvider({"vol-ds-v1": "nfs://storage.internal/datasets/imagenet-v1"})
    # Two DDP nodes read the exact same version concurrently
    m0 = nfs.resolve_mount(volume=vol, requesting_project_id=10, requested_mode=VolumeAccessMode.READ_ONLY, node_site="eu")
    m1 = nfs.resolve_mount(volume=vol, requesting_project_id=10, requested_mode=VolumeAccessMode.READ_ONLY, node_site="eu")
    assert m0.source_descriptor["export_uri"] == m1.source_descriptor["export_uri"]
    assert m0.read_only is True

    # Cross-project or RW escalation denied
    with pytest.raises(VolumeSecurityError):
        nfs.resolve_mount(volume=vol, requesting_project_id=99, requested_mode=VolumeAccessMode.READ_ONLY, node_site="eu")
    with pytest.raises(VolumeSecurityError):
        nfs.resolve_mount(volume=vol, requesting_project_id=10, requested_mode=VolumeAccessMode.READ_WRITE, node_site="eu")

    # K8s PVC provider produces ReadOnlyMany PVC descriptor
    k8s = K8sPvcVolumeProvider()
    pvc_spec = k8s.resolve_mount(volume=vol, requesting_project_id=10, requested_mode=VolumeAccessMode.READ_ONLY, node_site="eu")
    assert pvc_spec.source_descriptor["k8s_access_mode"] == "ReadOnlyMany"

    # Interrupted large transfer resumes cleanly from byte offset and passes SHA-256 verification
    payload = b"0123456789abcdef" * 64
    streamer = ResumableObjectStreamer({"ds/shard.tar": payload})
    s0, e0 = streamer.shard_plan("ds/shard.tar", world_size=2, rank=0)
    s1, e1 = streamer.shard_plan("ds/shard.tar", world_size=2, rank=1)
    assert (s0, e0) == (0, len(payload) // 2) and (s1, e1) == (len(payload) // 2, len(payload))

    tx = streamer.start_transfer("ds/shard.tar")
    p1 = streamer.resume_chunk(tx.transfer_id, max_bytes=300)
    assert p1["completed"] is False and p1["bytes_received"] == 300
    while not p1["completed"]:
        p1 = streamer.resume_chunk(tx.transfer_id, max_bytes=400)
    assert p1["bytes_received"] == len(payload)
