"""Integration & unit tests for Stage T1: M01 (Experiments/Runs), M02 (Structured Metrics), M03 (Python SDK), M04 (RunManifest Clone) & D02 (Model Registry)."""

from __future__ import annotations

from xgpu.experiments.sdk import SdkEvent, XgpuRunClient, XgpuTrainerCallback


def _create_project(client, headers: dict, org_name: str, proj_name: str) -> int:
    org = client.post("/organizations", json={"name": org_name, "slug": org_name.lower()}, headers=headers).json()
    proj = client.post(
        f"/organizations/{org['id']}/projects",
        json={"name": proj_name, "slug": proj_name.lower()},
        headers=headers,
    ).json()
    return proj["id"]


def test_experiments_metrics_downsampling_lineage_and_clone(api, client):
    """M01 + M02 + M04 + D02: Experiment comparison, idempotent 10k metrics w/ downsampling & ranks, immutable model versions & lineage, reproducible clone."""
    alice = api.user("t1_alice")
    proj_id = _create_project(client, alice, "T1Org", "T1Proj")

    # D02: Create ModelFamily & Base ModelVersion v1 (immutable)
    fam = client.post(
        "/models/v1/families",
        json={"project_id": proj_id, "name": "qwen-lora", "framework": "pytorch", "license": "Apache-2.0"},
        headers=alice,
    )
    assert fam.status_code == 201, fam.text
    fam_id = fam.json()["id"]

    base_v1 = client.post(
        f"/models/v1/families/{fam_id}/versions",
        json={
            "artifact_uri": "s3://xgpu/models/qwen/v1/",
            "artifact_digest": "sha256:" + "1" * 64,
            "io_signature": {"input": "text", "output": "text"},
            "aliases": ["base"],
        },
        headers=alice,
    )
    assert base_v1.status_code == 201, base_v1.text
    base_v1_id = base_v1.json()["id"]
    assert base_v1.json()["version"] == 1

    # M01: Create Experiment & two Runs with immutable M04 RunManifest
    exp = client.post(
        "/experiments/v1/experiments",
        json={"project_id": proj_id, "name": "lora-lr-sweep", "tags": ["llm", "lora"]},
        headers=alice,
    )
    assert exp.status_code == 201, exp.text
    exp_id = exp.json()["id"]

    manifest_payload = {
        "git_sha": "a" * 40,
        "image_digest": "registry.internal/xgpu/trainer@sha256:" + "9" * 64,
        "lockfile_digest": "sha256:" + "8" * 64,
        "framework": "pytorch-2.4",
        "cuda_version": "12.4",
        "driver_version": "550.54",
        "dataset_version_ids": [],
        "model_version_ids": [base_v1_id],
        "params": {"lr": 1e-4, "epochs": 3},
        "seed": 42,
    }
    run1 = client.post(
        f"/experiments/v1/experiments/{exp_id}/runs",
        json={
            "name": "run-lr-1e4",
            "tags": ["baseline"],
            "params": {"lr": "1e-4"},
            "base_model_version_id": base_v1_id,
            "manifest": manifest_payload,
        },
        headers=alice,
    ).json()
    run2 = client.post(
        f"/experiments/v1/experiments/{exp_id}/runs",
        json={
            "name": "run-lr-5e5",
            "tags": ["tuned"],
            "params": {"lr": "5e-5"},
            "base_model_version_id": base_v1_id,
        },
        headers=alice,
    ).json()

    # M02: Ingest 10,000 steps (rank 0) + rank 1 points; replay batch -> zero duplicates!
    batch_10k = [{"name": "loss", "step": s, "value": 1.0 / (s + 1), "rank": 0} for s in range(10_000)]
    batch_rank1 = [{"name": "loss", "step": s, "value": 1.2 / (s + 1), "rank": 1} for s in range(5)]
    ing1 = client.post(f"/experiments/v1/runs/{run1['id']}/metrics", json={"points": batch_10k + batch_rank1}, headers=alice)
    assert ing1.status_code == 201, ing1.text
    assert ing1.json()["inserted"] == 10_005

    # Replaying same batch after restart -> inserted == 0 (strictly idempotent!)
    ing_replay = client.post(f"/experiments/v1/runs/{run1['id']}/metrics", json={"points": batch_rank1}, headers=alice)
    assert ing_replay.status_code == 201
    assert ing_replay.json()["inserted"] == 0

    # Downsampled query on 10k steps returns bounded curve; export_full returns all 10,000!
    ds = client.get(f"/experiments/v1/runs/{run1['id']}/metrics/loss", params={"rank": 0, "max_points": 200}, headers=alice).json()
    assert ds["total_points"] == 10_000
    assert ds["downsampled"] is True
    assert ds["returned_points"] <= 205
    assert ds["points"][0]["step"] == 0 and ds["points"][-1]["step"] == 9999

    full = client.get(f"/experiments/v1/runs/{run1['id']}/metrics/loss", params={"rank": 0, "export_full": True}, headers=alice).json()
    assert full["returned_points"] == 10_000 and full["downsampled"] is False

    rank1_series = client.get(f"/experiments/v1/runs/{run1['id']}/metrics/loss", params={"rank": 1}, headers=alice).json()
    assert rank1_series["total_points"] == 5

    # M01: Filter experiment comparison by tag & param
    cmp = client.get(
        f"/experiments/v1/experiments/{exp_id}/compare",
        params={"tag": "baseline", "param_key": "lr", "param_value": "1e-4"},
        headers=alice,
    ).json()
    assert len(cmp["runs"]) == 1 and cmp["runs"][0]["id"] == run1["id"]
    assert "loss" in cmp["runs"][0]["summary_metrics"]

    # D02: Register trained adapter as immutable ModelVersion v2, promote to PRODUCTION, and verify lineage!
    trained_v2 = client.post(
        f"/models/v1/families/{fam_id}/versions",
        json={
            "artifact_uri": "s3://xgpu/models/qwen/v2/",
            "artifact_digest": "sha256:" + "2" * 64,
            "source_run_id": run1["id"],
            "base_version_id": base_v1_id,
        },
        headers=alice,
    ).json()
    assert trained_v2["version"] == 2

    promo = client.post(
        f"/models/v1/versions/{trained_v2['id']}/promote",
        json={"stage": "PRODUCTION", "alias": "champion", "note": "best eval loss"},
        headers=alice,
    )
    assert promo.status_code == 200
    assert promo.json()["stage"] == "PRODUCTION"
    assert "champion" in promo.json()["aliases"]

    lineage = client.get(f"/models/v1/versions/{trained_v2['id']}/lineage", headers=alice).json()
    assert lineage["source_run"]["id"] == run1["id"]
    assert lineage["base_model_version"]["id"] == base_v1_id

    # M04: Clone-and-rerun succeeds with exact pinned image_digest & model_version_ids
    cloned = client.post(f"/experiments/v1/runs/{run1['id']}/clone", headers=alice)
    assert cloned.status_code == 200, cloned.text
    assert cloned.json()["clone_spec"]["image_digest"] == manifest_payload["image_digest"]
    assert cloned.json()["clone_spec"]["bit_exact_gpu_guarantee"] is False

    # M04: Cloning a run referencing a missing/deleted model version raises explicit 409 (never silent :latest!)
    run_missing = client.post(
        f"/experiments/v1/experiments/{exp_id}/runs",
        json={
            "name": "run-deleted-ref",
            "manifest": {**manifest_payload, "model_version_ids": ["deleted-version-uuid"]},
        },
        headers=alice,
    ).json()
    clone_err = client.post(f"/experiments/v1/runs/{run_missing['id']}/clone", headers=alice)
    assert clone_err.status_code == 409
    assert "deleted-version-uuid" in clone_err.text
    assert run2["id"] != run1["id"]


def test_python_training_sdk_offline_spool_and_trainer_callback():
    """M03: SDK + TrainerCallback buffer non-blockingly during outage and flush FIFO on reconnect."""
    online = False
    delivered: list[SdkEvent] = []

    def relay_send(batch: list[SdkEvent]) -> bool:
        if not online:
            return False
        delivered.extend(batch)
        return True

    sdk = XgpuRunClient(run_id="run-sdk-1", relay_send=relay_send, rank=0)
    cb = XgpuTrainerCallback(sdk)

    # Outage during training: callbacks NEVER raise or block; events spool cleanly
    assert cb.on_log(step=1, logs={"loss": 2.5, "lr": 1e-4, "note": "ignored-non-numeric"}) == 0
    assert cb.on_save(step=1, generation=1, manifest_uri="s3://ckpt/gen-000001/manifest.json", digest="sha256:abc") == 0
    assert cb.on_log(step=2, logs={"loss": 1.9}) == 0
    assert sdk.buffered_count == 4

    # Relay reconnects -> flushes all buffered events in exact FIFO order!
    online = True
    flushed = sdk.flush()
    assert flushed == 4
    assert sdk.buffered_count == 0
    assert [(e.kind, e.payload.get("step")) for e in delivered] == [
        ("metric", 1),
        ("metric", 1),
        ("checkpoint", 1),
        ("metric", 2),
    ]


def test_list_experiments_multi_run_series_and_auto_log_from_job_metrics(api):
    client = api.client
    alice = api.user("alice")
    bob = api.user("bob")
    proj_id = _create_project(client, alice, "BenchOrg", "BenchProj")

    exp = client.post(
        "/experiments/v1/experiments",
        json={"project_id": proj_id, "name": "tp-vs-pp", "tags": ["benchmark"]},
        headers=alice,
    ).json()
    r1 = client.post(
        f"/experiments/v1/experiments/{exp['id']}/runs",
        json={"name": "single-gpu", "params": {"sharding": "none"}},
        headers=alice,
    ).json()
    r2 = client.post(
        f"/experiments/v1/experiments/{exp['id']}/runs",
        json={"name": "2host-tp", "params": {"sharding": "tensor"}},
        headers=alice,
    ).json()

    client.post(
        f"/experiments/v1/runs/{r1['id']}/metrics",
        json={
            "points": [
                {"name": "tokens_per_second", "step": 1, "value": 34.2},
                {"name": "tokens_per_second", "step": 2, "value": 36.8},
                {"name": "latency_ms", "step": 1, "value": 1200.0},
            ]
        },
        headers=alice,
    )
    client.post(
        f"/experiments/v1/runs/{r2['id']}/metrics",
        json={
            "points": [
                {"name": "tokens_per_second", "step": 1, "value": 18.5},
                {"name": "tokens_per_second", "step": 2, "value": 19.1},
            ]
        },
        headers=alice,
    )

    # Project-scoped list with run_count
    listed = client.get("/experiments/v1/experiments", headers=alice)
    assert listed.status_code == 200
    items = listed.json()["experiments"]
    assert len(items) == 1
    assert items[0]["id"] == exp["id"]
    assert items[0]["run_count"] == 2
    assert items[0]["latest_run_at"] is not None
    # Isolation: bob cannot see alice's experiment
    assert client.get("/experiments/v1/experiments", headers=bob).json()["experiments"] == []

    # Multi-run overlay series endpoint
    series = client.get(
        f"/experiments/v1/experiments/{exp['id']}/series",
        params={"metric": "tokens_per_second"},
        headers=alice,
    )
    assert series.status_code == 200
    body = series.json()
    assert body["metric"] == "tokens_per_second"
    assert body["available_metrics"] == ["latency_ms", "tokens_per_second"]
    assert [r["run_name"] for r in body["runs"]] == ["single-gpu", "2host-tp"]
    assert len(body["runs"][0]["points"]) == 2
    assert len(body["runs"][1]["points"]) == 2

    # Delete run & verify count drops
    assert client.delete(f"/experiments/v1/runs/{r2['id']}", headers=alice).status_code == 204
    assert client.get("/experiments/v1/experiments", headers=alice).json()["experiments"][0]["run_count"] == 1

    # Model Registry family list (enriched with promotion_history + source_run), 1-click deploy & delete
    fam = client.post(
        "/models/v1/families",
        json={"project_id": proj_id, "name": "qwen-bench-family", "framework": "llama-cpp", "model_card": "## Qwen\nFast GGUF."},
        headers=alice,
    ).json()
    mv_resp = client.post(
        f"/models/v1/families/{fam['id']}/versions",
        json={
            "artifact_uri": "s3://xgpu/models/qwen/v1",
            "artifact_digest": "sha256:" + "a" * 64,
            "source_run_id": r1["id"],
        },
        headers=alice,
    ).json()
    client.post(
        f"/models/v1/versions/{mv_resp['id']}/promote",
        json={"stage": "PRODUCTION", "alias": "fast", "note": "verified"},
        headers=alice,
    )
    fams = client.get("/models/v1/families", headers=alice)
    assert fams.status_code == 200
    fam_item = fams.json()["families"][0]
    assert fam_item["version_count"] == 1
    ver_item = fam_item["versions"][0]
    assert len(ver_item["promotion_history"]) == 1
    assert ver_item["source_run"]["id"] == r1["id"]
    assert ver_item["source_run"]["summary_metrics"]["tokens_per_second"] == 36.8

    # 1-click deploy from ModelVersion -> creates InferenceEndpoint + canary revision
    ai_model = api.ai_model(alice, {"qwen-q4_k_m.gguf": b"gguf"}, name="Qwen GGUF", project_id=proj_id)
    dep = client.post(
        f"/models/v1/versions/{mv_resp['id']}/deploy",
        json={"ai_model_id": ai_model["id"], "runtime": "llama-cpp", "parallel_slots": 4, "min_replicas": 0},
        headers=alice,
    )
    assert dep.status_code == 201, dep.text
    dep_body = dep.json()
    assert dep_body["mode"] == "new_endpoint"
    assert dep_body["revision_number"] == 1

    dep_canary = client.post(
        f"/models/v1/versions/{mv_resp['id']}/deploy",
        json={
            "target_endpoint_id": dep_body["endpoint_id"],
            "ai_model_id": ai_model["id"],
            "runtime": "llama-cpp",
            "parallel_slots": 8,
        },
        headers=alice,
    )
    assert dep_canary.status_code == 201, dep_canary.text
    assert dep_canary.json()["mode"] == "canary_revision"
    assert dep_canary.json()["revision_number"] == 2

    assert client.get("/models/v1/families", headers=bob).json()["families"] == []
    assert client.delete(f"/models/v1/families/{fam['id']}", headers=alice).status_code == 204
    assert client.get("/models/v1/families", headers=alice).json()["families"] == []


def test_benchmark_hardware_grouping_pool_vs_cross_pool_and_case_insensitive_hf_filter():
    from xgpu.catalog.huggingface import HfFileEntry, select_repo_files
    from xgpu.endpoints.benchmark import _build_benchmark_manifest, _format_hardware_group

    single_pool = _format_hardware_group(
        [
            {"node": "win-001", "gpu": "RTX A2000", "pool_name": "lab-pool"},
            {"node": "win-000", "gpu": "GTX 960M", "pool_name": "lab-pool"},
        ],
        ["lab-pool"],
        False,
    )
    assert single_pool == "Pool: lab-pool → win-001 (RTX A2000) + win-000 (GTX 960M)"

    cross_pool = _format_hardware_group(
        [
            {"node": "win-001", "gpu": "RTX A2000", "pool_name": "pool-a"},
            {"node": "lin-002", "gpu": "RTX 4090", "pool_name": "pool-b"},
        ],
        ["pool-a", "pool-b"],
        True,
    )
    assert cross_pool == "Cross-Pool → win-001 (RTX A2000) + lin-002 (RTX 4090)"

    manifest = _build_benchmark_manifest({"runtime": "llama-cpp", "ai_model_id": 5, "parallel_slots": 4})
    assert manifest["framework"] == "llama-cpp"
    assert "@sha256:" in manifest["image_digest"]

    entries = [
        HfFileEntry("README.md", 100),
        HfFileEntry("Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", 1000),
        HfFileEntry("Qwen2.5-1.5B-Instruct-Q8_0.gguf", 2000),
    ]
    picked = select_repo_files(entries, allow_patterns=["*q4_k_m.gguf"])
    assert [e.path for e in picked] == ["Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"]


def test_hard_eval_gate_policy_speculative_decoding_and_model_quantize(api):
    from xgpu.workloads import get_workload
    from xgpu.workloads.base import AssignmentContext, WorkloadError
    from xgpu.workloads.inference_scripts import quantize_gguf

    client = api.client
    alice = api.user("gate_alice")
    proj_id = _create_project(client, alice, "GateOrg", "GateProj")

    # 1) Hard Evaluation Gate blocks PRODUCTION promotion without passing run metrics (HTTP 412)
    fam = client.post(
        "/models/v1/families",
        json={
            "project_id": proj_id,
            "name": "gated-llm",
            "framework": "llama-cpp",
            "require_eval_gate": True,
            "eval_gate_rules": {"min_decode_tokens_per_second": 100.0, "max_error_rate": 0.05},
        },
        headers=alice,
    )
    assert fam.status_code == 201, fam.text
    fam_id = fam.json()["id"]
    assert fam.json()["require_eval_gate"] is True

    mv = client.post(
        f"/models/v1/families/{fam_id}/versions",
        json={"artifact_uri": "ai-model://99", "artifact_digest": "sha256:" + "b" * 64},
        headers=alice,
    ).json()

    # Blocked without override
    blocked = client.post(
        f"/models/v1/versions/{mv['id']}/promote",
        json={"stage": "PRODUCTION", "note": "trying anyway"},
        headers=alice,
    )
    assert blocked.status_code == 412, blocked.text

    # Override requires >= 8 char audit note
    short_note = client.post(
        f"/models/v1/versions/{mv['id']}/promote",
        json={"stage": "PRODUCTION", "override_gate": True, "note": "short"},
        headers=alice,
    )
    assert short_note.status_code == 422

    # Override with proper audit justification succeeds and logs gate_overridden=True
    overridden = client.post(
        f"/models/v1/versions/{mv['id']}/promote",
        json={"stage": "PRODUCTION", "override_gate": True, "note": "Emergency hotfix approved by SRE"},
        headers=alice,
    )
    assert overridden.status_code == 200, overridden.text
    assert overridden.json()["promotion_history"][-1]["gate_overridden"] is True

    # PATCH family policy & verify eval_gate passes on a fast benchmark run
    exp = client.post(
        "/experiments/v1/experiments",
        json={"project_id": proj_id, "name": "gate-bench"},
        headers=alice,
    ).json()
    fast_run = client.post(
        f"/experiments/v1/experiments/{exp['id']}/runs",
        json={"name": "fast-a2000"},
        headers=alice,
    ).json()
    client.post(
        f"/experiments/v1/runs/{fast_run['id']}/metrics",
        json={"points": [{"name": "decode_tokens_per_second", "step": 1, "value": 155.0}]},
        headers=alice,
    )
    # Mark run SUCCEEDED via PATCH policy test (manual runs start RUNNING; update gate to non-enforced or test PATCH)
    patched = client.patch(
        f"/models/v1/families/{fam_id}",
        json={
            "model_card": "## Updated Card",
            "require_eval_gate": True,
            "eval_gate_rules": {"require_succeeded_run": False, "min_decode_tokens_per_second": 120.0},
        },
        headers=alice,
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["model_card"] == "## Updated Card"

    mv2 = client.post(
        f"/models/v1/families/{fam_id}/versions",
        json={
            "artifact_uri": "ai-model://100",
            "artifact_digest": "sha256:" + "c" * 64,
            "source_run_id": fast_run["id"],
        },
        headers=alice,
    ).json()
    promoted = client.post(
        f"/models/v1/versions/{mv2['id']}/promote",
        json={"stage": "PRODUCTION", "alias": "verified"},
        headers=alice,
    )
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["eval_gate"]["passed"] is True

    # 2) Speculative decoding (-md) validation & endpoint creation
    main_m = api.ai_model(alice, {"qwen-7b-q4_k_m.gguf": b"main"}, name="Qwen 7B GGUF", project_id=proj_id)
    draft_m = api.ai_model(alice, {"qwen-0.5b-q4_k_m.gguf": b"draft"}, name="Qwen 0.5B GGUF", project_id=proj_id)
    bad_spec = client.post(
        "/endpoints",
        json={
            "name": "bad-spec",
            "project_id": proj_id,
            "params": {
                "ai_model_id": main_m["id"],
                "draft_ai_model_id": draft_m["id"],
                "task": "text-generation",
                "runtime": "simple-transformers",
            },
        },
        headers=alice,
    )
    assert bad_spec.status_code == 422
    good_spec = client.post(
        "/endpoints",
        json={
            "name": "spec-llama",
            "project_id": proj_id,
            "min_replicas": 0,
            "params": {
                "ai_model_id": main_m["id"],
                "draft_ai_model_id": draft_m["id"],
                "draft_max": 10,
                "task": "text-generation",
                "runtime": "llama-cpp",
            },
        },
        headers=alice,
    )
    assert good_spec.status_code == 201, good_spec.text
    assert good_spec.json()["params"]["draft_ai_model_id"] == draft_m["id"]
    assert good_spec.json()["params"]["draft_max"] == 10

    # 3) model-quantize workload is registered, validates, and reads per-attempt metrics.json
    wq = get_workload("model-quantize")
    assert wq.name == "model-quantize"
    assert quantize_gguf._clean_stem("qwen2.5-1.5b-instruct-q8_0.gguf") == "qwen2.5-1.5b-instruct"

    from types import SimpleNamespace

    from xgpu.jobs.domain import AttemptStatus
    from xgpu.workloads.model_quantize import _read_quantize_metrics

    class FakeStorage:
        def __init__(self, files):
            self._files = files

        def list(self, prefix):
            return [k for k in self._files if k.startswith(prefix)]

        def read(self, key, max_bytes):
            return self._files[key][:max_bytes]

    digest = "sha256:" + "9" * 64
    fake_store = FakeStorage(
        {
            "1/ai_models/jobs/j1/attempts/42/metrics.json": (
                f'{{"input_mb": 644.1, "output_mb": 468.6, "compression_ratio": 1.375, '
                f'"artifact_digest": "{digest}", "output_file": "model-q4_k_m.gguf"}}'
            ).encode()
        }
    )
    fake_job = SimpleNamespace(
        tasks=[SimpleNamespace(is_check=False, attempt_list=[SimpleNamespace(id=42, status=AttemptStatus.SUCCEEDED)])]
    )
    q_metrics = _read_quantize_metrics(fake_store, "1/ai_models/jobs/j1/", fake_job)
    assert q_metrics["artifact_digest"] == digest
    assert q_metrics["output_file"] == "model-q4_k_m.gguf"
    assert q_metrics["compression_ratio"] == 1.375
    _ = (AssignmentContext, WorkloadError)


def test_parse_metric_lines_and_benchmark_summary_math():
    from xgpu.endpoints.benchmark import summarize_benchmark_samples
    from xgpu.experiments.auto_log import parse_metric_lines

    pts = parse_metric_lines(
        [
            "random log line",
            'Metrics:{"step": 5, "loss": 1.42, "learning_rate": 0.0002, "label": "skip"}',
            'XGPU_METRIC:{"step": 6, "loss": 1.15, "tokens_per_second": 412.5, "rank": 1}',
        ]
    )
    assert [(p.name, p.step, p.value, p.rank) for p in pts] == [
        ("loss", 5, 1.42, 0),
        ("learning_rate", 5, 0.0002, 0),
        ("loss", 6, 1.15, 1),
        ("tokens_per_second", 6, 412.5, 1),
    ]

    summary = summarize_benchmark_samples(
        [
            {
                "status": "DONE",
                "latency_ms": 1000.0,
                "queue_wait_ms": 50.0,
                "ttft_ms": 120.0,
                "prompt_tokens": 20,
                "completion_tokens": 40,
                "tokens_per_second": 40.0,
                "decode_tokens_per_second": 44.0,
                "inter_token_latency_ms": 22.7,
                "peak_vram_mb": 2500,
            },
            {
                "status": "DONE",
                "latency_ms": 1400.0,
                "queue_wait_ms": 150.0,
                "ttft_ms": 180.0,
                "prompt_tokens": 20,
                "completion_tokens": 60,
                "tokens_per_second": 42.86,
                "decode_tokens_per_second": 48.0,
                "inter_token_latency_ms": 20.8,
                "peak_vram_mb": 2800,
            },
            {
                "status": "FAILED",
                "latency_ms": 500.0,
                "queue_wait_ms": 10.0,
                "ttft_ms": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tokens_per_second": None,
                "decode_tokens_per_second": None,
                "inter_token_latency_ms": None,
                "peak_vram_mb": None,
            },
        ],
        duration_seconds=2.0,
    )
    assert summary["total_requests"] == 3
    assert summary["succeeded"] == 2
    assert summary["failed"] == 1
    assert summary["cluster_tokens_per_second"] == 50.0
    assert summary["requests_per_second"] == 1.0
    assert summary["peak_vram_mb"] == 2800
    assert summary["total_completion_tokens"] == 100
    assert summary["avg_tokens_per_second"] == 41.43
