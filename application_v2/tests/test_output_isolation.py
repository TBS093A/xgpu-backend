"""Only the outputs of the accepted attempt are published and handed out."""

from __future__ import annotations

from datetime import timedelta
from xgpu.clock import utcnow
from xgpu.jobs.domain import AttemptStatus
from xgpu.workloads.outputs import attempt_output_prefix


def test_late_upload_from_lost_attempt_does_not_overwrite_published_outputs(api) -> None:
    owner = api.user("retry_owner")
    srv = api.server(owner, name="gpu-1", tasks_limit=1)
    scene = api.blend_model(owner, name="retry-scene")
    job = api.render_job(owner, scene["id"], frame_start=1, frame_end=1)

    t0 = utcnow()
    api.schedule(now=t0)
    hb1 = api.heartbeat(srv)
    assert len(hb1["assignments"]) == 1
    a1 = hb1["assignments"][0]
    a1_id = a1["attempt_id"]
    a1_prefix = a1["outputs"]["prefix"]
    assert f"attempts/{a1_id}/" in a1_prefix

    # Attempt 1 starts, then loses lease before finishing
    api.event(srv, a1_id, status="RUNNING")
    api.schedule(now=t0 + timedelta(seconds=120))  # expires lease -> LOST & requeued!

    # Attempt 2 picks up the task with a DISTINCT isolated prefix
    api.heartbeat(srv)
    api.schedule(now=utcnow())
    hb2 = api.heartbeat(srv)
    assert len(hb2["assignments"]) == 1
    a2 = hb2["assignments"][0]
    a2_id = a2["attempt_id"]
    a2_prefix = a2["outputs"]["prefix"]
    assert a2_id != a1_id
    assert f"attempts/{a2_id}/" in a2_prefix
    assert a2_prefix != a1_prefix

    # Attempt 2 writes the real accepted frame and completes SUCCEEDED
    api.event(srv, a2_id, status="RUNNING")
    api.storage.put(a2_prefix + "frame_0001.png", b"GOOD_FRAME_FROM_ATTEMPT_2")
    api.event(srv, a2_id, status="SUCCEEDED")
    api.schedule(now=t0 + timedelta(seconds=130))

    # Late / stale upload from Attempt 1 arrives AFTER Attempt 2 succeeded!
    api.storage.put(a1_prefix + "frame_0001.png", b"STALE_CORRUPT_FRAME_FROM_ATTEMPT_1")

    # Published manifest & GET /jobs/{id}/outputs strictly point to Attempt 2's file!
    manifest_resp = api.client.get(f"/jobs/{job['id']}/outputs/manifest", headers=owner)
    assert manifest_resp.status_code == 200, manifest_resp.text
    manifest = manifest_resp.json()
    assert len(manifest["files"]) == 1
    assert manifest["files"][0]["attempt_id"] == a2_id
    assert manifest["files"][0]["key"] == a2_prefix + "frame_0001.png"
    assert api.storage.read(manifest["files"][0]["key"], 1024) == b"GOOD_FRAME_FROM_ATTEMPT_2"

    outputs_resp = api.client.get(f"/jobs/{job['id']}/outputs", headers=owner)
    assert outputs_resp.status_code == 200, outputs_resp.text
    items = outputs_resp.json()["items"]
    assert len(items) == 1
    assert items[0]["name"] == "frame_0001.png"
    assert f"attempts/{a2_id}/frame_0001.png" in items[0]["url"]
    assert f"attempts/{a1_id}/" not in items[0]["url"]


def test_publish_accepted_outputs_works_with_minio_storage_adapter() -> None:
    """Regression: publish_accepted_outputs must use Storage.put_bytes(), not FakeStorage-only put()."""
    from types import SimpleNamespace

    from xgpu.storage.base import MinioStorage
    from xgpu.workloads.outputs import (
        append_published_manifest_entry,
        publish_accepted_outputs,
        read_published_manifest,
    )

    assert not hasattr(MinioStorage, "put"), "MinioStorage must expose put_bytes(), not put()"

    class _StubMinioResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def close(self) -> None:
            pass

        def release_conn(self) -> None:
            pass

    class _StubMinioClient:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {}

        def put_object(self, bucket: str, key: str, data, length: int):
            raw = data.read(length)
            assert len(raw) == length
            self.objects[(bucket, key)] = raw
            return SimpleNamespace(etag="etag-1", version_id="v1")

        def list_objects(self, bucket: str, prefix: str = "", recursive: bool = True):
            return [
                SimpleNamespace(object_name=k, size=len(v))
                for (b, k), v in sorted(self.objects.items())
                if b == bucket and k.startswith(prefix)
            ]

        def stat_object(self, bucket: str, key: str):
            return SimpleNamespace(size=len(self.objects[(bucket, key)]))

        def get_object(self, bucket: str, key: str):
            return _StubMinioResponse(self.objects[(bucket, key)])

    stub = _StubMinioClient()
    storage = MinioStorage.__new__(MinioStorage)
    storage._client = stub
    storage._signer = stub
    storage._bucket = "xgpu"

    base_prefix = "7/renders/job-minio-1/"
    attempt_prefix = attempt_output_prefix(base_prefix, 42)
    storage.put_bytes(attempt_prefix + "frame_0001.png", b"PNGDATA")

    job = SimpleNamespace(
        id="job-minio-1",
        user_id=7,
        tasks=[
            SimpleNamespace(
                id=10,
                index=0,
                is_check=False,
                attempt_list=[SimpleNamespace(id=42, status=AttemptStatus.SUCCEEDED)],
            )
        ],
    )

    manifest = publish_accepted_outputs(storage, job, base_prefix)
    assert len(manifest["files"]) == 1
    assert manifest["files"][0]["key"] == attempt_prefix + "frame_0001.png"

    loaded = read_published_manifest(storage, job)
    assert loaded == manifest

    updated = append_published_manifest_entry(
        storage,
        job.user_id,
        job.id,
        name="video/video.mp4",
        key=base_prefix + "video/video.mp4",
        attempt_id=99,
        task_id=20,
    )
    assert updated is not None
    assert [f["name"] for f in read_published_manifest(storage, job)["files"]] == [
        "frame_0001.png",
        "video/video.mp4",
    ]


def test_transfer_refresh_returns_only_manifest_accepted_outputs(api, client):
    """POST /jobs/{id}/transfer-refresh uses published manifest so stale failed-attempt files never leak."""
    alice = api.user("manifest_refresh_alice")
    model = api.blend_model(alice)
    srv = api.server(alice, name="manifest-worker")
    job = api.render_job(alice, model["id"], frame_start=1, frame_end=1, frames_per_task=1)

    # Attempt 1 writes a stale file to its attempt-isolated prefix and fails
    api.schedule()
    (a1,) = api.heartbeat(srv)["assignments"]
    api.event(srv, a1["attempt_id"], status="RUNNING")
    stale_key = a1["outputs"]["prefix"] + "stale_corrupt.png"
    api.storage.put(stale_key, b"CORRUPT")
    api.event(srv, a1["attempt_id"], status="FAILED", error="transient worker crash")

    # Attempt 2 writes the real output and succeeds
    api.schedule()
    (a2,) = api.heartbeat(srv)["assignments"]
    api.event(srv, a2["attempt_id"], status="RUNNING")
    good_key = a2["outputs"]["prefix"] + "frame_0001.png"
    api.storage.put(good_key, b"PNGDATA")
    api.event(srv, a2["attempt_id"], status="SUCCEEDED")
    assert api.job(alice, job["id"])["status"] == "SUCCEEDED"

    # Refresh download links: ONLY the accepted attempt's file is exposed, NEVER the stale attempt 1 file!
    refreshed = client.post(f"/jobs/{job['id']}/transfer-refresh", headers=alice)
    assert refreshed.status_code == 200, refreshed.text
    body = refreshed.json()
    assert body["manifest_backed"] is True
    files = body["files"]
    assert len(files) == 1
    assert files[0]["key"] == good_key
    assert all("stale_corrupt" not in f["key"] for f in files)


def test_late_succeeded_from_expired_attempt_and_duplicate_succeeded_publish_and_bill_once(api) -> None:
    """P0 invariant: expired Attempt A sends late SUCCEEDED, Attempt B sends SUCCEEDED twice -> 1 publish, 1 billing."""
    from decimal import Decimal

    from xgpu.billing.models import AllocationUsage
    from xgpu.db import SessionLocal

    owner = api.user("late_cb_owner")
    srv = api.server(
        owner,
        name="late-cb-gpu",
        tasks_limit=1,
        gpus=[{"index": 0, "uuid": "GPU-LATE-CB-0", "name": "NVIDIA RTX 4090", "memory": 24000}],
    )
    scene = api.blend_model(owner, name="late-cb-scene")
    job = api.render_job(owner, scene["id"], frame_start=1, frame_end=1)

    t0 = utcnow()
    api.schedule(now=t0)
    (a1,) = api.heartbeat(srv)["assignments"]
    a1_id = a1["attempt_id"]
    api.event(srv, a1_id, status="RUNNING")
    api.storage.put(a1["outputs"]["prefix"] + "frame_0001.png", b"STALE_A")

    # Lease expires -> Attempt A becomes LOST and task is requeued
    api.schedule(now=t0 + timedelta(seconds=120))
    api.heartbeat(srv)
    api.schedule(now=utcnow())
    (a2,) = api.heartbeat(srv)["assignments"]
    a2_id = a2["attempt_id"]
    assert a2_id != a1_id

    api.event(srv, a2_id, status="RUNNING")
    api.storage.put(a2["outputs"]["prefix"] + "frame_0001.png", b"ACCEPTED_B")

    # 1) Late SUCCEEDED from expired Attempt A arrives while Attempt B is running — MUST NOT publish A!
    api.event(srv, a1_id, status="SUCCEEDED")

    # 2) Attempt B sends SUCCEEDED twice (duplicate callback replay)
    api.event(srv, a2_id, status="SUCCEEDED")
    bal_after_first = Decimal(api.client.get("/credits", headers=owner).json()["balance"])
    api.event(srv, a2_id, status="SUCCEEDED")
    bal_after_dup = Decimal(api.client.get("/credits", headers=owner).json()["balance"])
    api.schedule(now=utcnow() + timedelta(seconds=5))
    bal_after_reconcile = Decimal(api.client.get("/credits", headers=owner).json()["balance"])

    # Exactly ONE published manifest entry pointing strictly to Attempt B
    manifest = api.client.get(f"/jobs/{job['id']}/outputs/manifest", headers=owner).json()
    assert len(manifest["files"]) == 1
    assert manifest["files"][0]["attempt_id"] == a2_id
    assert api.storage.read(manifest["files"][0]["key"], 1024) == b"ACCEPTED_B"

    # Duplicate SUCCEEDED & post-completion reconcile MUST NEVER double-bill!
    assert bal_after_dup == bal_after_first
    assert bal_after_reconcile == bal_after_first
    with SessionLocal() as session:
        b_slices = session.query(AllocationUsage).filter(AllocationUsage.attempt_id == a2_id).all()
        assert len(b_slices) <= 1
