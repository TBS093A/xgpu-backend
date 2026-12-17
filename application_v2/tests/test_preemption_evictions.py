"""Evictions, driven directly: which guests are victims, in what order, and what make_room stops.

The scenarios of test_preemption.py go through the whole reconciler. These build guest attempts
through the API and then call ``xgpu.scheduling.preemption`` themselves, so each of its rules
(the victim query and its locks, the order, the counters, the room left) is checked on its own.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from xgpu.clock import utcnow
from xgpu.compute.models import Server
from xgpu.db import SessionLocal
from xgpu.jobs import service
from xgpu.jobs.domain import AttemptStatus
from xgpu.jobs.models import Attempt, Job, Task, TaskGroup
from xgpu.scheduling.placement import Candidate
from xgpu.scheduling.preemption import Evictions, Victim
from xgpu.scheduling.resources import GPUDevice, ResourceCapacity, ResourceRequest

REASON = "preempted by job test"


def admin_update(api, headers, **fields):
    root = api.login("root", "root-password")
    response = api.client.put(f"/admin/users/{api.user_id(headers)}", json=fields, headers=root)
    assert response.status_code == 200, response.text


def render(api, headers, priority=0) -> str:
    body = {
        "workload_type": "blender-render",
        "params": {"model_id": api.blend_model(headers)["id"], "frame_start": 1, "frame_end": 1},
        "priority": priority,
    }
    response = api.client.post("/jobs", json=body, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def lora(api, headers, priority=0) -> str:
    model = api.ai_model(headers, ("config.json", "model.safetensors", "tokenizer.json"))
    dataset = api.dataset(headers, {"train.txt": b"hello world"})
    body = {
        "workload_type": "lora-finetune",
        "params": {"ai_model_id": model["id"], "dataset_id": dataset["id"]},
        "priority": priority,
    }
    response = api.client.post("/jobs", json=body, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def world(api):
    """Alice (who may use priority 10) runs guest work on Bob's shared 4-slot node."""
    alice, bob = api.user("alice"), api.user("bob")
    admin_update(api, alice, max_priority=10)
    node = api.server(bob, shared=True, tasks_limit=4, capabilities=("blender-render", "lora-finetune"))

    def run(*jobs: str, running: bool | set[str] = True) -> dict[str, int]:
        """Schedule the jobs onto the node; report RUNNING (all, or just those named)."""
        api.schedule()
        attempts = {a["job_id"]: a["attempt_id"] for a in api.heartbeat(node)["assignments"]}
        assert set(attempts) == set(jobs)
        for job_id, attempt_id in attempts.items():
            if running is True or (running and job_id in running):
                api.event(node, attempt_id, status="RUNNING")
        return attempts

    return SimpleNamespace(api=api, alice=alice, bob=bob, node=node, bob_id=api.user_id(bob), run=run)


def candidate(world, *, free_slots=0, active=4, capacity=None) -> Candidate:
    return Candidate(
        server_id=world.node["id"],
        owner_id=world.bob_id,
        site="default",
        is_shared=True,
        capabilities=frozenset({"blender-render"}),
        free_slots=free_slots,
        active=active,
        gpu_memory_mb=24_000,
        capacity=capacity,
    )


def full_capacity(world, db) -> ResourceCapacity:
    """The node's GPUs, every one held by an attempt."""
    uuids = [f"GPU-{world.node['id']}-{i}" for i in range(4)]
    gpus = tuple(GPUDevice(uuid=u, index=i, name="RTX", memory_mb=24_000) for i, u in enumerate(uuids))
    return ResourceCapacity(gpus=gpus, free_gpus=())


def victims(db, server_id) -> dict[int, Victim]:
    return {v.attempt.id: v for v in Evictions(db, [server_id]).by_server[server_id]}


# --- who is a victim ---------------------------------------------------------------------------


def test_victims_are_the_active_guest_attempts_of_the_servers_asked_for(world):
    api = world.api
    urgent, idle, done = render(api, world.alice, priority=3), render(api, world.alice), render(api, world.alice)
    own = render(api, world.bob)
    attempts = world.run(urgent, idle, done, own, running={urgent, done})
    api.event(world.node, attempts[done], status="SUCCEEDED")
    other = api.server(world.bob, name="empty", capabilities=())

    with SessionLocal() as db:
        found = victims(db, world.node["id"])
        assert set(found) == {attempts[urgent], attempts[idle]}  # not Bob's own work, not finished work
        assert found[attempts[urgent]].priority == 3
        assert found[attempts[idle]].priority == 0
        assert not Evictions(db, [other["id"]])  # guests elsewhere are not this server's victims


def test_a_victim_carries_the_resources_and_start_of_its_attempt(world):
    api = world.api
    busy, fresh = render(api, world.alice), render(api, world.alice)
    attempts = world.run(busy, fresh, running={busy})
    assigned = datetime(2026, 1, 1, 12, 0)
    with SessionLocal() as db:
        attempt = db.get(Attempt, attempts[busy])
        attempt.assigned_at, attempt.started_at = assigned, assigned + timedelta(minutes=5)
        attempt.allocated_cpu_cores, attempt.allocated_ram_mb = 2.5, 4096
        db.get(Attempt, attempts[fresh]).allocated_cpu_cores = 0.0
        db.commit()

    with SessionLocal() as db:
        found = victims(db, world.node["id"])
        running, waiting = found[attempts[busy]], found[attempts[fresh]]
        assert running.started_at == assigned + timedelta(minutes=5)  # started, not assigned
        assert waiting.started_at == db.get(Attempt, attempts[fresh]).assigned_at  # not started yet
        assert (running.cpu_cores, running.ram_mb) == (2.5, 4096)
        assert (waiting.cpu_cores, waiting.ram_mb) == (0.0, 0)
        assert running.gpu_uuids == tuple(db.get(Attempt, attempts[busy]).allocated_gpu_uuids)


def test_a_group_of_two_or_more_is_a_gang_and_a_single_task_is_not(world):
    api = world.api
    pair, single = render(api, world.alice), render(api, world.alice)
    attempts = world.run(pair, single)
    with SessionLocal() as db:
        group = db.get(Attempt, attempts[pair]).task.group
        group.size = 2
        db.commit()

    with SessionLocal() as db:
        found = victims(db, world.node["id"])
        assert found[attempts[pair]].gang is True
        assert found[attempts[single]].gang is False


def test_a_job_of_a_workload_no_longer_installed_has_no_checkpoint_grace(world):
    api = world.api
    job = render(api, world.alice)
    attempts = world.run(job)
    with SessionLocal() as db:
        db.get(Job, job).workload_type = "retired-workload"
        db.commit()

    with SessionLocal() as db:
        assert victims(db, world.node["id"])[attempts[job]].checkpoint_grace_seconds == 0


# --- locks -------------------------------------------------------------------------------------


def _lock_timeout(db):
    db.execute(text("SET LOCAL lock_timeout = '2s'"))  # a wait on a lock fails the test, not hangs it


def test_a_guest_locked_by_another_transaction_is_skipped_not_waited_for(world):
    api = world.api
    locked, free = render(api, world.alice), render(api, world.alice)
    attempts = world.run(locked, free)

    with SessionLocal() as holder, SessionLocal() as db:
        holder.query(Attempt).filter(Attempt.id == attempts[locked]).with_for_update().one()
        _lock_timeout(db)
        assert set(victims(db, world.node["id"])) == {attempts[free]}
        holder.rollback()


def test_a_locked_server_or_task_row_does_not_hide_its_guests(world):
    """Only the attempt and job rows are locked (the order expire_leases uses), not the rest."""
    api = world.api
    job = render(api, world.alice)
    attempts = world.run(job)

    with SessionLocal() as holder, SessionLocal() as db:
        holder.query(Server).filter(Server.id == world.node["id"]).with_for_update().one()
        holder.query(Task).filter(Task.job_id == job).with_for_update().all()
        holder.query(TaskGroup).join(Task, Task.group_id == TaskGroup.id).filter(Task.job_id == job).with_for_update(
            of=TaskGroup
        ).all()
        _lock_timeout(db)
        assert set(victims(db, world.node["id"])) == {attempts[job]}
        holder.rollback()


# --- order -------------------------------------------------------------------------------------


def test_among_equal_guests_the_one_started_last_goes_first():
    early = Victim(attempt=None, priority=0, gang=False, started_at=datetime(2026, 1, 1, 10))
    late = Victim(attempt=None, priority=0, gang=False, started_at=datetime(2026, 1, 1, 11))
    assert sorted([early, late], key=Victim.sort_key) == [late, early]  # the least work lost


# --- make_room ---------------------------------------------------------------------------------


def test_make_room_stops_the_cheapest_guest_until_a_slot_is_free(world):
    api = world.api
    cheap, dear = render(api, world.alice), render(api, world.alice, priority=3)
    attempts = world.run(cheap, dear)
    now = utcnow()

    with SessionLocal() as db:
        evictions = Evictions(db, [world.node["id"]])
        target = candidate(world, free_slots=0, active=3)
        outcome = evictions.make_room([target], user_id=world.bob_id, priority=5, now=now, reason=REASON)

        assert (outcome.preempted_now, outcome.checkpoint_requested) == (1, 0)
        assert outcome.waiting_for_checkpoint is False
        assert (target.free_slots, target.active) == (1, 2)
        stopped = db.get(Attempt, attempts[cheap])
        assert stopped.status == AttemptStatus.PREEMPTED
        assert (stopped.finished_at, stopped.error) == (now, REASON)
        assert db.get(Attempt, attempts[dear]).status == AttemptStatus.RUNNING
        assert [v.attempt.id for v in evictions.by_server[world.node["id"]]] == [attempts[dear]]


def test_make_room_stops_guests_until_the_request_fits_even_with_a_slot_free(world):
    api = world.api
    first, second, third = (render(api, world.alice) for _ in range(3))
    world.run(first, second, third)

    with SessionLocal() as db:
        evictions = Evictions(db, [world.node["id"]])
        target = candidate(world, free_slots=1, active=3, capacity=full_capacity(world, db))
        need = ResourceRequest(gpu_count=2)
        outcome = evictions.make_room(
            [target], user_id=world.bob_id, priority=0, now=utcnow(), reason=REASON, req=need
        )

        assert outcome.preempted_now == 2
        assert (target.free_slots, target.active) == (3, 1)
        assert target.capacity.fits(need)
        assert len(evictions.by_server[world.node["id"]]) == 1


def test_a_guest_that_finished_meanwhile_is_dropped_and_the_next_one_stopped(world):
    """A gang peer's preemption can end other attempts on the node within the same pass."""
    api = world.api
    gone, next_ = render(api, world.alice), render(api, world.alice, priority=3)
    attempts = world.run(gone, next_)
    now = utcnow()

    with SessionLocal() as db:
        evictions = Evictions(db, [world.node["id"]])
        service.preempt_attempt(db, db.get(Attempt, attempts[gone]), now, "elsewhere")
        target = candidate(world, free_slots=0, active=2)
        outcome = evictions.make_room([target], user_id=world.bob_id, priority=5, now=now, reason=REASON)

        assert outcome.preempted_now == 1
        assert db.get(Attempt, attempts[next_]).status == AttemptStatus.PREEMPTED
        assert evictions.by_server[world.node["id"]] == []


def test_a_checkpointing_guest_is_asked_to_save_and_waited_for(world):
    api = world.api
    trainer = lora(api, world.alice)
    attempts = world.run(trainer)
    now = utcnow()

    with SessionLocal() as db:
        evictions = Evictions(db, [world.node["id"]])
        target = candidate(world, free_slots=0, active=1)
        outcome = evictions.make_room([target], user_id=world.bob_id, priority=5, now=now, reason=REASON)

        assert (outcome.preempted_now, outcome.checkpoint_requested) == (0, 1)
        assert outcome.waiting_for_checkpoint is True
        asked = db.get(Attempt, attempts[trainer])
        assert asked.status == AttemptStatus.CHECKPOINT_REQUESTED
        assert asked.checkpoint_reason == REASON
        assert (target.free_slots, target.active) == (0, 1)  # its GPU stays fenced until it saves


def test_every_checkpointing_guest_a_request_needs_is_asked(world):
    api = world.api
    first, second = lora(api, world.alice), lora(api, world.alice)
    world.run(first, second)

    with SessionLocal() as db:
        evictions = Evictions(db, [world.node["id"]])
        target = candidate(world, free_slots=2, active=2, capacity=full_capacity(world, db))
        outcome = evictions.make_room(
            [target], user_id=world.bob_id, priority=5, now=utcnow(), reason=REASON, req=ResourceRequest(gpu_count=2)
        )

        assert (outcome.preempted_now, outcome.checkpoint_requested) == (0, 2)
        assert outcome.waiting_for_checkpoint is True


def test_a_grace_of_one_second_is_still_a_checkpoint_window(world):
    api = world.api
    job = render(api, world.alice)
    attempts = world.run(job)

    with SessionLocal() as db:
        evictions = Evictions(db, [world.node["id"]])
        (victim,) = evictions.by_server[world.node["id"]]
        victim.checkpoint_grace_seconds = 1
        outcome = evictions.make_room(
            [candidate(world, active=1)], user_id=world.bob_id, priority=5, now=utcnow(), reason=REASON
        )

        assert outcome.checkpoint_requested == 1
        assert db.get(Attempt, attempts[job]).status == AttemptStatus.CHECKPOINT_REQUESTED


# --- no more guests stopped than the room needs ------------------------------------------------


def test_a_guest_already_saving_its_checkpoint_frees_the_slot_so_no_other_guest_is_stopped(world):
    api = world.api
    saving, other = lora(api, world.alice), render(api, world.alice, priority=3)
    attempts = world.run(saving, other)
    now = utcnow()
    with SessionLocal() as db:
        service.request_graceful_preemption(db, db.get(Attempt, attempts[saving]), now, "earlier", grace_seconds=60)
        db.commit()

    with SessionLocal() as db:
        evictions = Evictions(db, [world.node["id"]])
        outcome = evictions.make_room(
            [candidate(world, active=2)], user_id=world.bob_id, priority=5, now=now, reason=REASON
        )

        assert outcome.waiting_for_checkpoint is True
        assert outcome.preempted_now == 0
        assert db.get(Attempt, attempts[other]).status == AttemptStatus.RUNNING


def test_a_guest_saving_its_checkpoint_counts_for_its_gpus_and_the_rest_are_still_found(world):
    """Two GPUs are needed: the checkpointing guest frees one, so one more guest is stopped."""
    api = world.api
    saving, other = lora(api, world.alice), render(api, world.alice, priority=3)
    attempts = world.run(saving, other)
    now = utcnow()
    with SessionLocal() as db:
        service.request_graceful_preemption(db, db.get(Attempt, attempts[saving]), now, "earlier", grace_seconds=60)
        db.commit()

    with SessionLocal() as db:
        evictions = Evictions(db, [world.node["id"]])
        target = candidate(world, free_slots=2, active=2, capacity=full_capacity(world, db))
        outcome = evictions.make_room(
            [target], user_id=world.bob_id, priority=5, now=now, reason=REASON, req=ResourceRequest(gpu_count=2)
        )

        assert (outcome.preempted_now, outcome.waiting_for_checkpoint) == (1, True)
        assert db.get(Attempt, attempts[other]).status == AttemptStatus.PREEMPTED


def test_the_owner_taking_one_slot_back_disturbs_one_guest(world):
    """A guest asked to checkpoint already frees the slot: the next guest keeps running."""
    api = world.api
    trainer, renderer = lora(api, world.alice), render(api, world.alice, priority=3)
    attempts = world.run(trainer, renderer)
    with SessionLocal() as db:
        db.get(Server, world.node["id"]).tasks_limit = 2  # the node is full
        db.commit()

    render(api, world.bob)
    report = api.schedule()

    assert report.preempted == 0
    with SessionLocal() as db:
        assert db.get(Attempt, attempts[trainer]).status == AttemptStatus.CHECKPOINT_REQUESTED
        assert db.get(Attempt, attempts[renderer]).status == AttemptStatus.RUNNING
