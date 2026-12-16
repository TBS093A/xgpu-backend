"""Adaptive hyper-parameter search: TPE proposals, ASHA pruning, budgets and restart recovery."""

from __future__ import annotations

from datetime import datetime, timedelta
from xgpu.db import SessionLocal, unit_of_work
from xgpu.jobs.models import Job
from xgpu.sweeps.models import Sweep
from xgpu.sweeps.hpo import (
    AdaptiveSearcher,
    AshaPruner,
    HpoStudyController,
    ParamDim,
    StudyBudget,
    TrialState,
)


def _finish_all(api, node, status="SUCCEEDED") -> list[dict]:
    api.schedule()
    finished = []
    for asgn in api.heartbeat(node)["assignments"]:
        api.event(node, asgn["attempt_id"], status="RUNNING")
        api.event(node, asgn["attempt_id"], status=status)
        finished.append(asgn)
    return finished


def _set_duration(job_id: str, seconds: float) -> None:
    with unit_of_work() as db:
        job = db.get(Job, job_id)
        job.started_at = datetime(2026, 6, 1, 12, 0, 0)
        job.finished_at = job.started_at + timedelta(seconds=seconds)


def test_adaptive_hpo_runs_workers_adapts_params_and_prunes_with_asha(api) -> None:
    alice = api.user("hpo_owner")
    node = api.server(alice, capabilities=("blender-render",), tasks_limit=10)
    scene = api.blend_model(alice, name="hpo-scene")

    resp = api.client.post(
        "/sweeps",
        headers=alice,
        json={
            "name": "adaptive-tpe-hpo",
            "workload_type": "blender-render",
            "params": {"model_id": scene["id"], "frame_start": 1, "frame_end": 1},
            "search_space": [
                {"name": "samples", "kind": "int", "low": 8, "high": 64},
                {"name": "resolution_x", "kind": "categorical", "choices": [320, 640, 1280]},
            ],
            "strategy": "tpe",
            "max_trials": 5,
            "max_parallel": 2,
            "n_startup_trials": 2,
            "seed": 7,
            "pruner": {"min_step": 1, "reduction_factor": 2, "min_trials_at_rung": 2},
            "objective": {"metric": "duration_seconds", "goal": "min"},
        },
    )
    assert resp.status_code == 201, resp.text
    created = resp.json()
    assert created["search_config"]["strategy"] == "tpe"
    # Up to max_parallel=2 startup trials launched as REAL worker Jobs
    assert len(created["trials"]) == 2
    assert all(t["job"] is not None for t in created["trials"])

    # Run startup trials 0 and 1 on worker and give trial 0 a much better metric (5s vs 95s)
    ran1 = _finish_all(api, node)
    assert len(ran1) == 2
    _set_duration(created["trials"][0]["job"]["id"], 5.0)
    _set_duration(created["trials"][1]["job"]["id"], 95.0)
    best_startup_res = created["trials"][0]["overrides"]["resolution_x"]

    # Reconciler reads worker metrics, persists TPE state to DB, and proposes guided trials 2 & 3!
    api.schedule()
    mid = api.client.get(f"/sweeps/{created['id']}", headers=alice).json()
    assert len(mid["trials"]) == 4
    assert mid["trials"][2]["job"] is not None and mid["trials"][3]["job"] is not None
    # TPE top-quantile guided sampling selects the winning categorical value from trial 0!
    assert mid["trials"][2]["overrides"]["resolution_x"] == best_startup_res
    assert mid["trials"][3]["overrides"]["resolution_x"] == best_startup_res

    # Verify snapshot is persisted in PostgreSQL (restart-safe)
    with SessionLocal() as db:
        row = db.get(Sweep, created["id"])
        assert row is not None and row.hpo_state is not None
        assert len(row.hpo_state["trials"]) == 4

    # Start trials 2 & 3 on worker, then report intermediate metrics -> ASHA prunes the worse one!
    api.schedule()
    active_asgns = api.heartbeat(node)["assignments"]
    assert len(active_asgns) == 2
    for a in active_asgns:
        api.event(node, a["attempt_id"], status="RUNNING")

    # Trial 2 reports low intermediate loss (4.0) -> stays RUNNING; Trial 3 reports bad loss (80.0) -> PRUNED!
    m2 = api.client.post(
        f"/sweeps/{created['id']}/trials/2/metrics",
        headers=alice,
        json={"step": 1, "value": 4.0},
    )
    assert m2.status_code == 200 and m2.json()["pruned"] is False
    m3 = api.client.post(
        f"/sweeps/{created['id']}/trials/3/metrics",
        headers=alice,
        json={"step": 1, "value": 80.0},
    )
    assert m3.status_code == 200 and m3.json()["pruned"] is True and m3.json()["state"] == "PRUNED"

    # Trial 3's job was cancelled and is recorded as PRUNED (NOT FAILED!)
    pruned_job = api.job(alice, mid["trials"][3]["job"]["id"])
    assert pruned_job["status"] == "CANCELLED"

    # Complete Trial 2 on worker -> reconciler launches final Trial 4 (max_trials=5)
    t2_job_id = mid["trials"][2]["job"]["id"]
    a_t2 = next(a for a in active_asgns if a["job_id"] == t2_job_id)
    api.event(node, a_t2["attempt_id"], status="SUCCEEDED")
    _set_duration(t2_job_id, 3.5)

    api.schedule()
    before_last = api.client.get(f"/sweeps/{created['id']}", headers=alice).json()
    assert len(before_last["trials"]) == 5

    # Run Trial 4 to completion
    _finish_all(api, node)
    _set_duration(before_last["trials"][4]["job"]["id"], 4.2)
    api.schedule()

    final = api.client.get(f"/sweeps/{created['id']}", headers=alice).json()
    assert final["status"] == "SUCCEEDED"
    assert final["result"]["pruned"] == 1
    assert final["result"]["failed"] == 0
    assert final["result"]["succeeded"] == 4
    assert final["result"]["best"]["trial"] == 2
    assert final["result"]["best"]["metric"] == 3.5
    assert final["result"]["stop_reason"] == "max_trials_reached"
    statuses = [row["status"] for row in final["result"]["trials"]]
    assert statuses[3] == "PRUNED"


def test_asha_pruning_budget_and_restart_recovery() -> None:
    space = [
        ParamDim("optimizer", "categorical", choices=("adamw", "sgd")),
        ParamDim("lr", "log_float", low=1e-5, high=1e-2),
        ParamDim("momentum", "float", low=0.5, high=0.99, when_param="optimizer", when_value="sgd"),
        ParamDim("batch_size", "int", low=8, high=64),
    ]
    searcher = AdaptiveSearcher(space=space, algorithm="tpe", maximize=True, seed=7, n_startup_trials=3)
    pruner = AshaPruner(min_step=1, reduction_factor=2, maximize=True, min_trials_at_rung=3)
    ctrl = HpoStudyController(
        study_id="study-llm-1",
        searcher=searcher,
        pruner=pruner,
        budget=StudyBudget(max_trials=10, max_gpu_hours=5.0),
    )

    # Run 4 startup trials + verify conditional param + ASHA pruning distinguishes PRUNED from FAILED
    for score, lat in [(0.92, 12.0), (0.88, 10.0), (0.85, 15.0)]:
        tr = ctrl.next_trial()
        assert tr is not None
        if tr.params["optimizer"] == "adamw":
            assert "momentum" not in tr.params
        else:
            assert "momentum" in tr.params
        ctrl.report_intermediate(tr.trial_id, step=1, value=score)
        ctrl.complete_trial(tr.trial_id, objective=score, gpu_hours=1.5, secondary_objectives={"latency_ms": lat})

    # 4th trial has terrible intermediate score at step 1 -> PRUNED (not FAILED!)
    t4 = ctrl.next_trial()
    assert t4 is not None
    st = ctrl.report_intermediate(t4.trial_id, step=1, value=0.20)
    assert st == TrialState.PRUNED
    assert t4.state != TrialState.FAILED

    # Pareto frontier keeps non-dominated accuracy vs latency trials
    front = ctrl.pareto_front("latency_ms", maximize_secondary=False)
    assert len(front) == 2

    # H03: Snapshot & restore after restart preserves state & enforces GPU-hour budget without duplicates
    restored = HpoStudyController.from_snapshot(ctrl.snapshot())
    assert len(restored.trials) == 4
    t5 = restored.next_trial()
    assert t5 is not None and t5.trial_id == 5
    restored.complete_trial(t5.trial_id, objective=0.95, gpu_hours=1.0)
    # Total GPU hours = 4.5 + 1.0 = 5.5 >= 5.0 -> stops creating new trials with explicit reason!
    assert restored.next_trial() is None
    assert restored.stop_reason == "max_gpu_hours_reached"
    best = restored.best_trial()
    assert best is not None and best.objective == 0.95
