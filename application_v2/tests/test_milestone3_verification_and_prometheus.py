"""Tests for Milestone 3: OpenEXR float verification, video dHash/SSIM verification,
node-owner verification rejection history API, and Prometheus QueryGateway adapter.
"""

from __future__ import annotations

import io
import json
import random
import struct
import zlib
from datetime import datetime, timezone
from unittest.mock import patch

from PIL import Image

from tests.conftest import FakeStorage
from xgpu.clock import utcnow
from xgpu.compute.models import Server, ServerStatus, ServerType
from xgpu.db import SessionLocal
from xgpu.jobs.domain import AttemptStatus, TaskStatus
from xgpu.jobs.models import Attempt, Job, Task, TaskGroup
from xgpu.telemetry.ports import InMemoryTelemetryStore
from xgpu.telemetry.sql_store import CompositeTelemetryStore, PrometheusMetricsQueryAdapter
from xgpu.verification.images import EXR_MAGIC, compare_stored_frames, decode_exr_floats, mean_exr_difference
from xgpu.verification.service import reject
from xgpu.verification.video import (
    compare_frame_sequences,
    compare_videos,
    dhash64,
    frame_ssim,
    hamming_distance,
)
from xgpu.workloads.blender_render import BlenderRender, BlenderRenderParams, OutputFormat
from xgpu.workloads.video_encode import VideoEncode, VideoEncodeParams


def _build_exr_rgb_float32(width: int, height: int, pixels: list[tuple[float, float, float]], *, zips: bool = False) -> bytes:
    """Build a minimal valid single-part scanline OpenEXR (RGB FLOAT32, NO_COMPRESSION or ZIPS)."""
    out = bytearray(EXR_MAGIC + struct.pack("<I", 2))  # version 2, scanline

    def add_attr(name: str, atype: str, val: bytes) -> None:
        out.extend(name.encode("ascii") + b"\x00" + atype.encode("ascii") + b"\x00")
        out.extend(struct.pack("<i", len(val)) + val)

    chlist = bytearray()
    for ch in ("B", "G", "R"):
        chlist.extend(ch.encode("ascii") + b"\x00" + struct.pack("<iB3sii", 2, 0, b"\x00\x00\x00", 1, 1))
    chlist.append(0)
    add_attr("channels", "chlist", bytes(chlist))
    add_attr("compression", "compression", bytes([2 if zips else 0]))
    add_attr("dataWindow", "box2i", struct.pack("<4i", 0, 0, width - 1, height - 1))
    out.append(0)  # end of header

    chunks: list[bytes] = []
    for y in range(height):
        row = pixels[y * width : (y + 1) * width]
        raw = bytearray()
        for idx in (2, 1, 0):  # B, G, R order
            raw.extend(struct.pack(f"<{width}f", *(p[idx] for p in row)))
        if zips:
            # Apply OpenEXR byte interleaving + predictor before zlib
            half = (len(raw) + 1) // 2
            interleaved = bytearray(len(raw))
            interleaved[:half] = raw[0::2]
            interleaved[half:] = raw[1::2]
            pred = bytearray(len(interleaved))
            pred[0] = interleaved[0]
            for i in range(1, len(interleaved)):
                pred[i] = (interleaved[i] - interleaved[i - 1] + 128) & 0xFF
            payload = zlib.compress(bytes(pred))
        else:
            payload = bytes(raw)
        chunks.append(struct.pack("<ii", y, len(payload)) + payload)

    table_pos = len(out)
    out.extend(b"\x00" * (8 * height))
    offsets: list[int] = []
    for chunk in chunks:
        offsets.append(len(out))
        out.extend(chunk)
    struct.pack_into(f"<{height}Q", out, table_pos, *offsets)
    return bytes(out)


def test_exr_float_verification_uncompressed_and_zips() -> None:
    base_pixels = [(2.5, 1.2, 0.4) for _ in range(16)]
    noisy_pixels = [(2.52, 1.19, 0.41) for _ in range(16)]
    bad_pixels = [(0.0, 0.0, 0.0) for _ in range(16)]

    exr_a = _build_exr_rgb_float32(4, 4, base_pixels, zips=False)
    exr_a_zips = _build_exr_rgb_float32(4, 4, noisy_pixels, zips=True)
    exr_bad = _build_exr_rgb_float32(4, 4, bad_pixels, zips=False)

    w, h, ch, vals = decode_exr_floats(exr_a_zips)
    assert (w, h) == (4, 4)
    assert ch == ["B", "G", "R"]
    assert len(vals) == 48

    assert mean_exr_difference(exr_a, exr_a_zips) < 0.02
    assert mean_exr_difference(exr_a, exr_bad) > 0.5

    storage = FakeStorage()
    storage.put_bytes("u/r/frame_0001.exr", exr_a)
    storage.put_bytes("u/c/frame_0001.exr", exr_a_zips)
    storage.put_bytes("u/b/frame_0001.exr", exr_bad)
    assert compare_stored_frames(storage, "u/r/frame_0001.exr", "u/c/frame_0001.exr") is None
    diff = compare_stored_frames(storage, "u/r/frame_0001.exr", "u/b/frame_0001.exr")
    assert diff is not None and "frame_0001.exr" in diff

    # BlenderRender now enables verification for OPEN_EXR
    params = BlenderRenderParams(model_id=1, frame_start=1, frame_end=5, output_format=OutputFormat.OPEN_EXR)
    spec = BlenderRender().check_spec(params, {"frame_start": 1, "frame_end": 5}, random.Random(42))
    assert spec is not None and 1 <= spec["frame_start"] <= 5


def test_video_dhash_ssim_and_fallback_verification() -> None:
    grad_a = Image.new("RGB", (64, 64))
    grad_b = Image.new("RGB", (64, 64))
    inv = Image.new("RGB", (64, 64))
    for y in range(64):
        for x in range(64):
            v = int((x + y) * 2) % 256
            grad_a.putpixel((x, y), (v, v, v))
            grad_b.putpixel((x, y), (min(255, v + 3), min(255, v + 2), v))
            inv.putpixel((x, y), (255 - v, 0, 255 - v))

    assert hamming_distance(dhash64(grad_a), dhash64(grad_b)) <= 4
    assert frame_ssim(grad_a, grad_b) > 0.98
    assert frame_ssim(grad_a, inv) < 0.2
    assert compare_frame_sequences([grad_a], [grad_b]) is None
    reason = compare_frame_sequences([grad_a], [inv])
    assert reason is not None and "frame 1" in reason

    # MP4 fallback when ffmpeg is absent
    ftyp = struct.pack(">I4s", 16, b"ftyp") + b"isom\x00\x00\x02\x00"
    mdat_a = struct.pack(">I4s", 24, b"mdat") + b"A" * 16
    mdat_b = struct.pack(">I4s", 64, b"mdat") + b"B" * 56
    with patch("xgpu.verification.video.shutil.which", return_value=None):
        assert compare_videos(ftyp + mdat_a, ftyp + mdat_a) is None
        bad = compare_videos(ftyp + mdat_a, ftyp + mdat_b)
        assert bad is not None
        invalid = compare_videos(b"not-an-mp4", ftyp + mdat_a)
        assert invalid is not None and "ftyp" in invalid

    # VideoEncode exposes check_spec
    vparams = VideoEncodeParams(render_id=1)
    assert VideoEncode().check_spec(vparams, {}, random.Random(1)) == {}


def test_server_verifications_endpoint_exposes_rejection_reason(api) -> None:
    owner = api.user("node_owner")
    other = api.user("other_user")
    owner_id = api.user_id(owner)
    other_id = api.user_id(other)

    with SessionLocal() as db:
        server = Server(
            user_id=owner_id,
            name="rtx-verify-01",
            type=ServerType.RENDER,
            status=ServerStatus.ONLINE,
            ram="32",
            site="default",
            is_shared=True,
            tasks_limit=1,
        )
        server.issue_token()
        db.add(server)
        db.flush()

        job = Job(user_id=other_id, workload_type="blender-render", params={"model_id": 1})
        db.add(job)
        db.flush()
        group = TaskGroup(job_id=job.id, index=0, status=TaskStatus.RUNNING)
        db.add(group)
        db.flush()
        task = Task(
            job_id=job.id, group_id=group.id, index=0, spec={"frame_start": 1, "frame_end": 1}, status=TaskStatus.RUNNING
        )
        db.add(task)
        db.flush()
        attempt = Attempt(
            task_id=task.id,
            server_id=server.id,
            status=AttemptStatus.SUCCEEDED,
            lease_expires_at=utcnow(),
            finished_at=utcnow(),
        )
        db.add(attempt)
        db.flush()

        reject(
            db,
            task,
            attempt,
            "result rejected by a check on another node: frame_0001.exr: frames differ by 82.0%",
            utcnow(),
        )
        db.commit()
        server_id = server.id
        attempt_id = attempt.id

    # Node owner sees the exact rejection reason
    resp = api.client.get(f"/servers/{server_id}/verifications", headers=owner)
    assert resp.status_code == 200
    rows = resp.json()
    assert len(rows) == 1
    assert rows[0]["attempt_id"] == attempt_id
    assert rows[0]["status"] == "REJECTED"
    assert "frame_0001.exr" in rows[0]["error"]

    # Another user without edit/read access to private server gets 403/404 when server is not shared
    with SessionLocal() as db:
        srv = db.get(Server, server_id)
        srv.is_shared = False
        db.commit()
    resp_other = api.client.get(f"/servers/{server_id}/verifications", headers=other)
    assert resp_other.status_code in (403, 404)


def test_prometheus_metrics_query_adapter_and_fallback() -> None:
    now_ts = int(datetime.now(timezone.utc).timestamp())
    prom_payload = {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [
                {
                    "metric": {
                        "project_id": "7",
                        "server_id": "12",
                        "device_uuid": "GPU-abc",
                        "device_index": "0",
                        "device_name": "RTX 4090",
                    },
                    "values": [[now_ts, "84.5"]],
                }
            ],
        },
    }

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    captured_urls: list[str] = []

    def _fake_urlopen(req, timeout=3.0):
        captured_urls.append(req.full_url)
        return _FakeResp(json.dumps(prom_payload).encode("utf-8"))

    adapter = PrometheusMetricsQueryAdapter("http://prometheus.internal:9090")
    composite = CompositeTelemetryStore(InMemoryTelemetryStore(), prometheus=adapter)
    with patch("xgpu.telemetry.sql_store.urllib.request.urlopen", side_effect=_fake_urlopen):
        history = composite.query_gpu_history(project_id=7, server_id=12, limit=10)
    assert len(history) == 1
    assert history[0]["gpu_util_pct"] == 84.5
    assert history[0]["device_uuid"] == "GPU-abc"
    assert "project_id%3D%227%22" in captured_urls[0]
    assert "server_id%3D%2212%22" in captured_urls[0]

    # Fallback to primary store if Prometheus is unreachable
    with patch("xgpu.telemetry.sql_store.urllib.request.urlopen", side_effect=OSError("connection refused")):
        fallback = composite.query_gpu_history(project_id=7, server_id=12, limit=10)
    assert fallback == []
