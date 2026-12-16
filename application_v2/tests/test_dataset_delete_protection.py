"""Datasets used by jobs cannot be deleted, and jobs pin the version they read."""

from __future__ import annotations

from xgpu.config import get_settings
from xgpu.db import unit_of_work
from xgpu.jobs.models import Job


def test_dataset_delete_blocked_for_ddp_and_container_batch_and_pinned_on_job(api, client, monkeypatch):
    """DELETE /datasets/{id} returns 409 for active PyTorch DDP (`data_dataset_id`) & Container Batch (`input_dataset_id`)."""
    monkeypatch.setenv("XGPU_CONTAINER_IMAGES", "nvcr.io/hpc/gromacs")
    get_settings.cache_clear()
    try:
        alice = api.user("ds_protect_alice")
        code_ds = api.dataset(alice, {"train.py": b"print('ok')\n"}, name="ddp-code")
        ddp_ds = api.dataset(alice, {"train.jsonl": b'{"x":1}\n'}, name="ddp-data")
        batch_ds = api.dataset(alice, {"input.csv": b"a,b\n1,2\n"}, name="batch-data")

        # PyTorch DDP uses `code_dataset_id` AND `data_dataset_id`
        ddp_job = client.post(
            "/jobs",
            json={
                "workload_type": "pytorch-ddp",
                "params": {
                    "world_size": 1,
                    "code_dataset_id": code_ds["id"],
                    "data_dataset_id": ddp_ds["id"],
                    "entrypoint": "train.py",
                },
            },
            headers=alice,
        )
        assert ddp_job.status_code == 201, ddp_job.text
        ddp_job_id = ddp_job.json()["id"]

        # Container Batch uses `input_dataset_id`
        batch_job = client.post(
            "/jobs",
            json={
                "workload_type": "container-batch",
                "params": {
                    "image": "nvcr.io/hpc/gromacs:2024.3",
                    "command": ["gmx", "mdrun"],
                    "input_dataset_id": batch_ds["id"],
                },
            },
            headers=alice,
        )
        assert batch_job.status_code == 201, batch_job.text
        batch_job_id = batch_job.json()["id"]

        # Verify pinned dataset_refs recorded on Job rows
        with unit_of_work() as db:
            j_ddp = db.get(Job, ddp_job_id)
            j_batch = db.get(Job, batch_job_id)
            expected_ddp_refs = sorted(
                [
                    {"dataset_id": code_ds["id"], "version": code_ds["active_version"]},
                    {"dataset_id": ddp_ds["id"], "version": ddp_ds["active_version"]},
                ],
                key=lambda r: r["dataset_id"],
            )
            assert j_ddp.dataset_refs == expected_ddp_refs
            assert j_batch.dataset_refs == [{"dataset_id": batch_ds["id"], "version": batch_ds["active_version"]}]

        # Deleting any dataset while its job is active MUST fail with 409 Conflict
        assert client.delete(f"/datasets/{code_ds['id']}", headers=alice).status_code == 409
        assert client.delete(f"/datasets/{ddp_ds['id']}", headers=alice).status_code == 409
        assert client.delete(f"/datasets/{batch_ds['id']}", headers=alice).status_code == 409

        # After cancelling the jobs, deletion succeeds
        assert client.post(f"/jobs/{ddp_job_id}/cancel", headers=alice).status_code == 200
        assert client.post(f"/jobs/{batch_job_id}/cancel", headers=alice).status_code == 200
        assert client.delete(f"/datasets/{code_ds['id']}", headers=alice).status_code in (200, 204)
        assert client.delete(f"/datasets/{ddp_ds['id']}", headers=alice).status_code in (200, 204)
        assert client.delete(f"/datasets/{batch_ds['id']}", headers=alice).status_code in (200, 204)
    finally:
        monkeypatch.delenv("XGPU_CONTAINER_IMAGES", raising=False)
        get_settings.cache_clear()
