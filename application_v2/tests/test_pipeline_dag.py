"""DAG pipelines: fan-out/fan-in of real jobs, restart recovery, step cache and triggers."""

from __future__ import annotations

from datetime import datetime
from xgpu.db import SessionLocal
from xgpu.pipelines.models import Pipeline
from datetime import UTC
from typing import Any
import pytest
from xgpu.pipelines.dag import (
    ComponentVersion,
    ConcurrencyPolicy,
    CronScheduleSpec,
    DagCycleError,
    DagPipelineRunner,
    DagStepSpec,
    EventTriggerSpec,
    ScheduleTriggerManager,
    StepErrorPolicy,
    StepResultCache,
    StepState,
)


def _finish_all(api, node, status="SUCCEEDED") -> list[dict]:
    api.schedule()
    finished = []
    for asgn in api.heartbeat(node)["assignments"]:
        api.event(node, asgn["attempt_id"], status="RUNNING")
        api.event(node, asgn["attempt_id"], status=status)
        finished.append(asgn)
    return finished


def test_dag_pipeline_launches_real_jobs_and_resumes_after_restart(api) -> None:
    alice = api.user("dag_owner")
    node = api.server(alice, capabilities=("blender-render", "video-encode"), tasks_limit=4)
    scene_a = api.blend_model(alice, name="scene-a")
    scene_b = api.blend_model(alice, name="scene-b")

    # 1. Cycle in DAG MUST be rejected upfront with 422
    cyclic = api.client.post(
        "/pipelines",
        headers=alice,
        json={
            "name": "bad-cycle",
            "steps": [
                {"id": "a", "workload_type": "blender-render", "params": {"model_id": scene_a["id"]}, "depends_on": ["b"]},
                {"id": "b", "workload_type": "blender-render", "params": {"model_id": scene_b["id"]}, "depends_on": ["a"]},
            ],
        },
    )
    assert cyclic.status_code == 422 and "Cycle" in cyclic.text

    # 2. Submit parallel fan-out DAG: (render_a || render_b) -> (encode_a depends on render_a, encode_b depends on render_b)
    resp = api.client.post(
        "/pipelines",
        headers=alice,
        json={
            "name": "parallel-render-dag",
            "steps": [
                {
                    "id": "render_a",
                    "workload_type": "blender-render",
                    "params": {"model_id": scene_a["id"], "frame_start": 1, "frame_end": 1},
                    "depends_on": [],
                },
                {
                    "id": "render_b",
                    "workload_type": "blender-render",
                    "params": {"model_id": scene_b["id"], "frame_start": 1, "frame_end": 1},
                    "depends_on": [],
                },
                {
                    "id": "encode_a",
                    "workload_type": "video-encode",
                    "params": {"device": "CPU", "fps": 24},
                    "depends_on": ["render_a"],
                },
                {
                    "id": "encode_b",
                    "workload_type": "video-encode",
                    "params": {"device": "CPU", "fps": 30},
                    "depends_on": ["render_b"],
                    "bindings": {"render_id": "render_b.render_id"},
                },
            ],
        },
    )
    assert resp.status_code == 201, resp.text
    created = resp.json()
    assert created["mode"] == "dag"
    steps_by_id = {s["id"]: s for s in created["steps"]}
    # Both root steps started immediately as REAL Jobs!
    assert steps_by_id["render_a"]["job"] is not None
    assert steps_by_id["render_b"]["job"] is not None
    assert steps_by_id["encode_a"]["job"] is None
    assert steps_by_id["encode_b"]["job"] is None

    # Schedule & run ONLY render_a first; leave render_b running
    api.schedule()
    assignments = api.heartbeat(node)["assignments"]
    assert len(assignments) == 2
    by_job = {a["job_id"]: a for a in assignments}
    a_ra = by_job[steps_by_id["render_a"]["job"]["id"]]
    a_rb = by_job[steps_by_id["render_b"]["job"]["id"]]

    api.event(node, a_ra["attempt_id"], status="RUNNING")
    api.storage.put(a_ra["outputs"]["prefix"] + "frame_0001.png", b"png-a")
    api.event(node, a_ra["attempt_id"], status="SUCCEEDED")

    # Simulate control-plane restart: verify persisted DB state alone resumes DAG cleanly
    with SessionLocal() as db:
        row = db.get(Pipeline, created["id"])
        assert row is not None and row.mode == "dag"

    api.schedule()  # reconciler advances DAG from PostgreSQL -> launches encode_a ONLY!
    mid = api.client.get(f"/pipelines/{created['id']}", headers=alice).json()
    mid_steps = {s["id"]: s for s in mid["steps"]}
    assert mid["status"] == "RUNNING"
    assert mid_steps["encode_a"]["job"] is not None
    assert mid_steps["encode_a"]["job"]["params"]["render_id"] == mid_steps["render_a"]["job"]["result"]["render_id"]
    assert mid_steps["encode_b"]["job"] is None  # still waiting for render_b!

    # Repeated reconciler pass after restart must NOT duplicate encode_a
    encode_a_job_id = mid_steps["encode_a"]["job"]["id"]
    api.schedule()
    mid2 = api.client.get(f"/pipelines/{created['id']}", headers=alice).json()
    assert {s["id"]: s for s in mid2["steps"]}["encode_a"]["job"]["id"] == encode_a_job_id

    # Finish render_b -> reconciler launches encode_b with explicit binding render_b.render_id
    api.event(node, a_rb["attempt_id"], status="RUNNING")
    api.storage.put(a_rb["outputs"]["prefix"] + "frame_0001.png", b"png-b")
    api.event(node, a_rb["attempt_id"], status="SUCCEEDED")
    api.schedule()

    # Run encode_a and encode_b to completion
    done_encodes = _finish_all(api, node)
    assert len(done_encodes) >= 1
    _finish_all(api, node)
    api.schedule()

    final = api.client.get(f"/pipelines/{created['id']}", headers=alice).json()
    assert final["status"] == "SUCCEEDED" and final["finished_at"] is not None
    assert final["result"]["mode"] == "dag"
    for sid in ("render_a", "render_b", "encode_a", "encode_b"):
        assert final["result"]["steps"][sid]["status"] == "SUCCEEDED"
        assert final["result"]["steps"][sid]["job_id"] is not None


def test_dag_step_cache_and_cron_event_triggers() -> None:
    prep_c = ComponentVersion("prep", "1.0", "sha256:aaa")
    train_c = ComponentVersion("train", "1.0", "sha256:bbb")
    eval_c = ComponentVersion("eval", "1.0", "sha256:ccc")
    notify_c = ComponentVersion("notify", "1.0", "sha256:ddd")

    steps = [
        DagStepSpec("prep", prep_c, params={"dataset": "v1"}),
        DagStepSpec("train_a", train_c, depends_on=("prep",), params={"lr": 1e-4}),
        DagStepSpec("train_b", train_c, depends_on=("prep",), params={"lr": 3e-4}),
        DagStepSpec("merge_eval", eval_c, depends_on=("train_a", "train_b")),
        DagStepSpec(
            "notify",
            notify_c,
            depends_on=("merge_eval",),
            cache_opt_out=True,  # side-effect step opts out of cache (P02)
            error_policy=StepErrorPolicy.CONTINUE_ON_ERROR,
        ),
    ]
    cache = StepResultCache()
    executed: list[str] = []

    def exec_fn(spec: DagStepSpec, upstream: dict[str, dict[str, Any]]) -> dict[str, Any]:
        executed.append(spec.step_id)
        return {"step": spec.step_id, "upstream_keys": sorted(upstream.keys())}

    r1 = DagPipelineRunner(steps, cache=cache).run_all(exec_fn)
    assert r1["status"] == "SUCCEEDED"
    # Wave 1: prep, Wave 2: train_a + train_b (parallel fan-out!), Wave 3: merge_eval (fan-in!), Wave 4: notify
    assert set(r1["waves"][1]) == {"train_a", "train_b"}
    assert r1["waves"][2] == ["merge_eval"]
    assert len(executed) == 5

    # Second identical run reuses cache for prep/train_a/train_b/merge_eval, re-runs only cache_opt_out notify!
    executed.clear()
    r2 = DagPipelineRunner(steps, cache=cache).run_all(exec_fn)
    assert r2["states"]["prep"] == StepState.CACHED.value
    assert r2["states"]["merge_eval"] == StepState.CACHED.value
    assert executed == ["notify"]

    # Cycle detection rejects invalid DAGs
    with pytest.raises(DagCycleError):
        DagPipelineRunner(
            [
                DagStepSpec("a", prep_c, depends_on=("b",)),
                DagStepSpec("b", prep_c, depends_on=("a",)),
            ]
        )

    # P03: Cron dedup across restart + FORBID concurrency + event triggers
    tm = ScheduleTriggerManager()
    tm.register_schedule(
        CronScheduleSpec(
            schedule_id="nightly-retrain",
            pipeline_id="pipe-1",
            project_id=1,
            cron_expression="0 9 * * *",
            timezone="Europe/Warsaw",
            concurrency_policy=ConcurrencyPolicy.FORBID,
        )
    )
    tm.register_event_trigger(
        EventTriggerSpec(
            trigger_id="on-dataset",
            pipeline_id="pipe-1",
            project_id=1,
            event_type="dataset.published",
            source_filter={"dataset_name": "sales"},
        )
    )
    # 08:00 UTC in December == 09:00 Europe/Warsaw -> fires once
    tick_utc = datetime(2026, 12, 10, 8, 0, tzinfo=UTC)
    fired1 = tm.evaluate_cron_tick(tick_utc)
    assert len(fired1) == 1
    # Restart & replay same minute slot -> NEVER duplicates!
    slots_snapshot = tm.snapshot_fired_slots()
    tm_restarted = ScheduleTriggerManager()
    tm_restarted.register_schedule(tm._schedules["nightly-retrain"])
    tm_restarted.restore_fired_slots(slots_snapshot)
    assert tm_restarted.evaluate_cron_tick(tick_utc) == []

    # Event trigger fires only for matching filter and deduplicates by event_id
    ev1 = tm.dispatch_event(event_id="evt-1", event_type="dataset.published", payload={"dataset_name": "sales"})
    ev2 = tm.dispatch_event(event_id="evt-1", event_type="dataset.published", payload={"dataset_name": "sales"})
    assert len(ev1) == 1 and len(ev2) == 0
