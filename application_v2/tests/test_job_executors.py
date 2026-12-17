"""Tests for job executor attribution on GET /jobs and GET /jobs/{id}."""

from __future__ import annotations


def test_job_list_and_detail_expose_executors_and_attempt_allocations(api):
    alice = api.user("alice")
    model = api.blend_model(alice)
    node = api.server(alice, name="workstation-4090", site="home-lab")
    self_resp = api.client.put(
        "/agent/v1/self",
        headers=node["agent"],
        json={
            "capabilities": ["blender-render"],
            "site": "home-lab",
            "gpu": [
                {"index": 0, "uuid": "GPU-4090-XYZ", "name": "NVIDIA RTX 4090", "memory": 24576, "vendor": "nvidia"}
            ],
        },
    )
    assert self_resp.status_code == 200

    job = api.render_job(alice, model["id"], frame_start=1, frame_end=2, frames_per_task=2, name="hero-shot")
    assert job["executors"] == []

    report = api.schedule()
    assert report.assigned == 1

    beat = api.heartbeat(node)
    assert len(beat["assignments"]) == 1
    attempt_id = beat["assignments"][0]["attempt_id"]
    assert api.event(node, attempt_id, status="RUNNING", progress=0.45)["accepted"]

    # GET /jobs returns batched executor summaries without lazy N+1 queries
    jobs_page = api.client.get("/jobs", headers=alice).json()["items"]
    listed = next(j for j in jobs_page if j["id"] == job["id"])
    assert listed["executors"] == [
        {
            "server_id": node["id"],
            "server_name": "workstation-4090",
            "site": "home-lab",
            "gpu_uuids": ["GPU-4090-XYZ"],
            "active": True,
        }
    ]

    # GET /jobs/{id} enriches both job.executors and each attempt's node/GPU metadata
    detail = api.job(alice, job["id"])
    assert detail["executors"][0]["server_name"] == "workstation-4090"
    attempt_detail = detail["tasks"][0]["attempt_list"][0]
    assert attempt_detail["server_id"] == node["id"]
    assert attempt_detail["server_name"] == "workstation-4090"
    assert attempt_detail["server_site"] == "home-lab"
    assert attempt_detail["allocated_gpu_uuids"] == ["GPU-4090-XYZ"]

    # After completion, historical executor remains visible with active=False
    assert api.event(node, attempt_id, status="SUCCEEDED")["accepted"]
    done = api.job(alice, job["id"])
    assert done["status"] == "SUCCEEDED"
    assert done["executors"][0]["server_name"] == "workstation-4090"
    assert done["executors"][0]["active"] is False
