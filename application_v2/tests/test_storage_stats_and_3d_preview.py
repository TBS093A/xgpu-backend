"""Tests for storage stats, per-row size_bytes, server capability availability, Blender 5.2 sockets, and .blend GLB preview."""

from __future__ import annotations

from pathlib import Path

from xgpu.catalog.storage_stats import invalidate_storage_cache
from xgpu.workloads.blender_render import BlenderRender, BlenderRenderParams


def test_storage_stats_and_per_item_sizes(client, api, storage):
    alice = api.user("alice_storage")
    storage._capacity_bytes = 10_000_000

    # Upload 3D model, AI model, and dataset
    m3d = client.post(
        "/3d/models",
        json={"name": "hero-scene", "extension": "blend", "size": "4096"},
        headers=alice,
    ).json()
    storage.put(m3d["path"], b"x" * 4096)

    ai_m = api.ai_model(alice, {"weights.safetensors": b"a" * 8192}, name="Fast LLM")
    ds = api.dataset(alice, {"img1.png": b"p" * 2048, "img2.png": b"q" * 1024}, name="Images")
    invalidate_storage_cache(storage)

    stats = client.get("/storage/stats", headers=alice)
    assert stats.status_code == 200, stats.text
    body = stats.json()
    assert body["sections"]["models_3d"]["count"] == 1
    assert body["sections"]["models_3d"]["size_bytes"] == 4096
    assert body["sections"]["ai_models"]["count"] == 1
    assert body["sections"]["ai_models"]["size_bytes"] == 8192
    assert body["sections"]["datasets"]["count"] == 1
    assert body["sections"]["datasets"]["size_bytes"] == 3072
    assert body["total_catalog_bytes"] == 4096 + 8192 + 3072
    assert body["capacity"]["total_bytes"] == 10_000_000
    assert body["capacity"]["free_bytes"] == 10_000_000 - body["capacity"]["used_bytes"]

    # Per-row size_bytes populated in list endpoints
    ai_list = client.get("/ai/models", headers=alice).json()["items"]
    assert ai_list[0]["id"] == ai_m["id"]
    assert ai_list[0]["size_bytes"] == 8192

    ds_list = client.get("/datasets", headers=alice).json()["items"]
    assert ds_list[0]["id"] == ds["id"]
    assert ds_list[0]["size_bytes"] == 3072

    m3d_list = client.get("/3d/models", headers=alice).json()["items"]
    assert m3d_list[0]["size_bytes"] == 4096


def test_server_availability_counts_online_workers_per_user(client, api):
    alice = api.user("alice_avail")
    bob = api.user("bob_avail")

    # Initially no online workers
    empty = client.get("/servers/availability", headers=alice)
    assert empty.status_code == 200, empty.text
    assert empty.json() == {"online_workers": 0, "capabilities": {}}

    # Register and bring online one render worker for Alice
    api.server(alice, name="render-01", capabilities=("blender-render", "blender-synthetic"))

    alice_avail = client.get("/servers/availability", headers=alice).json()
    assert alice_avail["online_workers"] == 1
    assert alice_avail["capabilities"]["blender-render"] == 1
    assert alice_avail["capabilities"]["blender-synthetic"] == 1

    # Bob cannot see Alice's private standalone worker
    bob_avail = client.get("/servers/availability", headers=bob).json()
    assert bob_avail["online_workers"] == 0
    assert bob_avail["capabilities"] == {}


def test_3d_model_preview_glb_endpoint_and_blender52_synthetic_socket(client, api, storage):
    alice = api.user("alice_preview")
    glb = client.post(
        "/3d/models",
        json={"name": "helmet", "extension": "glb", "size": "1024"},
        headers=alice,
    ).json()
    storage.put(glb["path"], b"glTF" + b"\x00" * 1020)
    invalidate_storage_cache(storage)

    glb_detail = client.get(f"/3d/models/{glb['id']}", headers=alice).json()
    assert glb_detail["preview_url"] == glb_detail["download_url"]
    assert glb_detail["preview_extension"] == "glb"

    # .blend has no preview_url until preview.glb is exported
    blend = client.post(
        "/3d/models",
        json={"name": "cube", "extension": "blend", "size": "2048"},
        headers=alice,
    ).json()
    storage.put(blend["path"], b"BLENDER" + b"\x00" * 2041)
    invalidate_storage_cache(storage)

    before = client.get(f"/3d/models/{blend['id']}", headers=alice).json()
    assert before["preview_url"] is None

    # POST /3d/models/{id}/preview submits and commits a fast blender-render preview_glb=True job
    resp = client.post(f"/3d/models/{blend['id']}/preview", headers=alice)
    assert resp.status_code == 202, resp.text
    assert resp.json()["model_id"] == blend["id"]
    preview_job_id = resp.json()["job_id"]
    assert preview_job_id
    fetched_job = client.get(f"/jobs/{preview_job_id}", headers=alice)
    assert fetched_job.status_code == 200, fetched_job.text

    # Command uses export_scene.gltf with --python-exit-code 1 and CPU requirement
    params = BlenderRenderParams(model_id=blend["id"], preview_glb=True)
    cmd = BlenderRender().build_command(params, 1, 1)
    assert "--python-exit-code" in cmd
    assert "export_scene.gltf" in cmd[-1]
    assert "XGPU_WORK_ROOT" in cmd[-1]
    assert BlenderRender().requirements(params).gpu is False

    # Once preview.glb exists in storage, detail returns preview_url
    prefix = blend["path"].rsplit("/", 1)[0] + "/"
    storage.put(f"{prefix}preview.glb", b"glTF-preview")
    invalidate_storage_cache(storage)
    after = client.get(f"/3d/models/{blend['id']}", headers=alice).json()
    assert after["preview_url"] is not None
    assert after["preview_extension"] == "glb"

    # Verify Blender 5.2 Object Index socket compatibility in synthetic.py
    synth_src = (
        Path(__file__).resolve().parents[1] / "xgpu" / "workloads" / "blender_scripts" / "synthetic.py"
    ).read_text()
    assert '"Object Index"' in synth_src
    assert "layers.scene = scene" in synth_src
