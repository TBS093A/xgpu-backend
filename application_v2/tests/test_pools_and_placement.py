"""Tests for ComputePools, PlacementConstraints, PendingReason & Dry-Run Placement (S03 + S04)."""

from __future__ import annotations

from dataclasses import replace

from xgpu import config
from xgpu.events.outbox import OutboxEvent, job_topic
from xgpu.scheduling.adapters import AgentPoolPlacementAdapter, KubernetesPlacementAdapter
from xgpu.scheduling.placement import Candidate, Constraints, evaluate_placement
from xgpu.scheduling.resources import GPUDevice, ResourceCapacity, ResourceRequest
from xgpu.scheduling.selectors import (
    PendingReason,
    PlacementConstraints,
    PoolWorkloadKind,
    Taint,
    TaintEffect,
    Toleration,
)


def _gpu_node(
    server_id: int,
    *,
    owner: int = 1,
    site: str = "site-a",
    shared: bool = True,
    free_slots: int = 2,
    gpu_name: str = "NVIDIA H100 80GB",
    gpu_count: int = 1,
    vram_mb: int = 80_000,
    vendor: str = "nvidia",
    caps: tuple[str, ...] = ("blender-render", "pytorch-ddp"),
    pool_name: str | None = None,
    pool_workload_kind: str = "general",
    pool_access_allowed: bool = True,
    region: str = "eu-central",
    labels: dict[str, str] | None = None,
    taints: tuple[Taint, ...] = (),
    address: str | None = "10.0.0.1",
) -> Candidate:
    gpus = tuple(
        GPUDevice(
            uuid=f"GPU-{server_id}-{idx}",
            index=idx,
            name=gpu_name,
            memory_mb=vram_mb,
            vendor=vendor,
        )
        for idx in range(gpu_count)
    )
    return Candidate(
        server_id=server_id,
        owner_id=owner,
        site=site,
        is_shared=shared,
        capabilities=frozenset(caps),
        free_slots=free_slots,
        active=0,
        gpu_memory_mb=vram_mb if gpu_count else 0,
        address=address,
        capacity=ResourceCapacity(
            total_cpu_cores=32.0,
            free_cpu_cores=32.0,
            total_ram_mb=131_072,
            free_ram_mb=131_072,
            gpus=gpus,
            free_gpus=gpus,
        ),
        pool_name=pool_name,
        pool_workload_kind=pool_workload_kind,
        pool_access_allowed=pool_access_allowed,
        region=region,
        labels=dict(labels or {}),
        taints=taints,
    )


# --- Unit tests: S03 selectors, pools, taints, fallbacks & adapters ------------------------------


def test_pool_and_gpu_model_selector_never_crosses_pool_without_fallback():
    training_a100 = _gpu_node(1, pool_name="training", pool_workload_kind="training", gpu_name="NVIDIA A100 80GB")
    inference_h100 = _gpu_node(2, pool_name="inference", pool_workload_kind="inference", gpu_name="NVIDIA H100 80GB")
    placement = PlacementConstraints.from_dict({"pool": "training", "node_selector": {"gpu.model": "H100"}})

    chosen, decision = evaluate_placement(
        [training_a100, inference_h100],
        size=1,
        user_id=1,
        workload="blender-render",
        req=ResourceRequest(gpu=True, gpu_count=1),
        limits=Constraints(placement=placement),
    )
    assert chosen is None
    assert not decision.schedulable
    assert decision.pending_reason == PendingReason.GPU_COUNT
    assert decision.unmet_requirements.get("gpu_model") == 1
    assert decision.unmet_requirements.get("pool_mismatch") == 1

    # Explicitly declaring fallback_pools allows falling back to inference pool
    with_fallback = PlacementConstraints.from_dict(
        {
            "pool": "training",
            "fallback_pools": ["inference"],
            "node_selector": {"gpu.model": "H100"},
        }
    )
    chosen2, decision2 = evaluate_placement(
        [training_a100, inference_h100],
        size=1,
        user_id=1,
        workload="blender-render",
        req=ResourceRequest(gpu=True, gpu_count=1),
        limits=Constraints(placement=with_fallback),
    )
    assert chosen2 is not None and [c.server_id for c in chosen2] == [2]
    assert decision2.schedulable is True
    assert decision2.matched_pool == "inference"
    assert decision2.used_fallback is True


def test_taints_and_tolerations_hard_and_soft():
    tainted_hard = _gpu_node(
        1,
        taints=(Taint(key="dedicated", value="llm", effect=TaintEffect.NO_SCHEDULE),),
    )
    tainted_soft = _gpu_node(
        2,
        vram_mb=96_000,
        taints=(Taint(key="spot", value="true", effect=TaintEffect.PREFER_NO_SCHEDULE),),
    )
    clean_smaller = _gpu_node(3, vram_mb=24_000)

    # Hard taint blocks untolerated job
    chosen, decision = evaluate_placement(
        [tainted_hard],
        size=1,
        user_id=1,
        workload="blender-render",
        req=ResourceRequest(gpu=True),
        limits=Constraints(),
    )
    assert chosen is None
    assert decision.pending_reason == PendingReason.POLICY
    assert decision.unmet_requirements["taint_not_tolerated"] == 1

    # Matching toleration allows landing on tainted_hard
    tol_placement = PlacementConstraints(
        tolerations=(Toleration(key="dedicated", operator="Equal", value="llm", effect=TaintEffect.NO_SCHEDULE),)
    )
    chosen_ok, decision_ok = evaluate_placement(
        [tainted_hard],
        size=1,
        user_id=1,
        workload="blender-render",
        req=ResourceRequest(gpu=True),
        limits=Constraints(placement=tol_placement),
    )
    assert chosen_ok is not None and chosen_ok[0].server_id == 1
    assert decision_ok.schedulable

    # Soft taint (PreferNoSchedule) is avoided in favor of clean node, but still usable alone
    chosen_pref, _ = evaluate_placement(
        [tainted_soft, clean_smaller],
        size=1,
        user_id=1,
        workload="blender-render",
        req=ResourceRequest(gpu=True),
        limits=Constraints(),
    )
    assert chosen_pref is not None and chosen_pref[0].server_id == 3


def test_pending_reason_distinguishes_all_required_categories():
    req_1gpu = ResourceRequest(gpu=True, gpu_count=1)
    req_4gpu = ResourceRequest(gpu=True, gpu_count=4)

    # 1. NO_CAPACITY (0 online nodes / all slots busy)
    _, dec_empty = evaluate_placement([], size=1, user_id=1, workload="blender-render", req=req_1gpu)
    assert dec_empty.pending_reason == PendingReason.NO_CAPACITY

    busy = _gpu_node(1, free_slots=0)
    _, dec_busy = evaluate_placement([busy], size=1, user_id=1, workload="blender-render", req=req_1gpu)
    assert dec_busy.pending_reason == PendingReason.NO_CAPACITY
    assert dec_busy.unmet_requirements["slots_busy"] == 1

    # 2. GPU_COUNT (node free, only 1 GPU, job wants 4)
    one_gpu = _gpu_node(2, gpu_count=1)
    _, dec_gpu = evaluate_placement([one_gpu], size=1, user_id=1, workload="blender-render", req=req_4gpu)
    assert dec_gpu.pending_reason == PendingReason.GPU_COUNT
    assert dec_gpu.unmet_requirements["gpu_count"] == 1

    # 3. CREDITS (shared node eligible if user had credits)
    other_shared = _gpu_node(3, owner=2, shared=True)
    _, dec_credits = evaluate_placement(
        [other_shared],
        size=1,
        user_id=1,
        workload="blender-render",
        req=req_1gpu,
        limits=Constraints(own_nodes_only=True, credits_blocked=True),
    )
    assert dec_credits.pending_reason == PendingReason.CREDITS
    assert dec_credits.credits_blocked is True

    # 4. QUOTA (shared node eligible if user had guest quota)
    _, dec_quota = evaluate_placement(
        [other_shared],
        size=1,
        user_id=1,
        workload="blender-render",
        req=req_1gpu,
        limits=Constraints(own_nodes_only=True, quota_blocked=True),
    )
    assert dec_quota.pending_reason == PendingReason.QUOTA
    assert dec_quota.quota_blocked is True

    # 5. NO_COMPATIBLE_SITE (2 eligible nodes on different sites, gang needs size=2 on one site)
    site_a = _gpu_node(4, site="site-a", address="10.0.0.4")
    site_b = _gpu_node(5, site="site-b", address="10.0.0.5")
    _, dec_site = evaluate_placement([site_a, site_b], size=2, user_id=1, workload="pytorch-ddp", req=req_1gpu)
    assert dec_site.pending_reason == PendingReason.NO_COMPATIBLE_SITE
    assert dec_site.eligible_nodes == 2

    # 6. POLICY (restricted pool access denied)
    restricted = _gpu_node(6, owner=2, shared=True, pool_name="vip", pool_access_allowed=False)
    _, dec_policy = evaluate_placement(
        [restricted],
        size=1,
        user_id=1,
        workload="blender-render",
        req=req_1gpu,
        limits=Constraints(placement=PlacementConstraints(pool="vip")),
    )
    assert dec_policy.pending_reason == PendingReason.POLICY
    assert dec_policy.unmet_requirements["pool_access_denied"] == 1


def test_placement_backend_adapters_translate_constraints():
    placement = PlacementConstraints(
        pool="training",
        fallback_pools=("general",),
        region="eu-west",
        workload_kind=PoolWorkloadKind.TRAINING,
        node_selector=(("interconnect", "nvlink"),),
        accelerator_vendor="nvidia",
        accelerator_models=("H100",),
        tolerations=(Toleration(key="dedicated", value="training", effect=TaintEffect.NO_SCHEDULE),),
    )
    req = ResourceRequest(gpu=True, gpu_count=2, cpu_cores=8.0, ram_mb=32_768)

    agent_spec = AgentPoolPlacementAdapter().translate(placement, req)
    assert agent_spec["backend"] == "agent-pool"
    assert agent_spec["pool_order"] == ["training", "general"]
    assert agent_spec["requirements"]["accelerator_models"] == ["H100"]

    k8s_spec = KubernetesPlacementAdapter().translate(placement, req)
    assert k8s_spec["backend"] == "kubernetes"
    assert k8s_spec["nodeSelector"]["xgpu.io/pool"] == "training"
    assert k8s_spec["nodeSelector"]["topology.kubernetes.io/region"] == "eu-west"
    assert k8s_spec["nodeSelector"]["xgpu.io/gpu-model"] == "H100"
    assert k8s_spec["resources"]["requests"]["nvidia.com/gpu"] == "2"


# --- Integration tests: API, ComputePool access policy, dry-run & outbox events ------------------


def test_compute_pool_access_policy_is_independent_of_acl_group_and_enforced_e2e(api):
    from xgpu.db import SessionLocal

    admin = api.login("root", "root-password")
    alice = api.user("alice")
    bob = api.user("bob")
    alice_id = api.user_id(alice)

    # Create a RESTRICTED training pool owned by bob (or admin)
    pool_resp = api.client.post(
        "/pools",
        json={
            "name": "training-h100",
            "workload_kind": "training",
            "region": "eu-central",
            "labels": {"tier": "prod"},
            "access_policy": "RESTRICTED",
        },
        headers=bob,
    )
    assert pool_resp.status_code == 201, pool_resp.text
    pool = pool_resp.json()

    # Register bob's H100 node in the restricted training pool and share it
    node = api.server(
        bob,
        shared=True,
        gpus=[{"name": "NVIDIA H100 80GB", "memory": 80_000, "uuid": "GPU-H100-1"}],
        capabilities=["blender-render"],
    )
    upd = api.client.put(f"/servers/{node['id']}", json={"pool_id": pool["id"]}, headers=bob)
    assert upd.status_code == 200, upd.text
    assert upd.json()["pool_name"] == "training-h100"

    # Dry-run for alice BEFORE pool access grant -> POLICY (pool_access_denied)
    model = api.blend_model(alice)
    plan_req = {
        "workload_type": "blender-render",
        "params": {"model_id": model["id"], "frame_start": 1, "frame_end": 1},
        "placement": {"pool": "training-h100", "node_selector": {"gpu.model": "H100", "tier": "prod"}},
    }
    plan = api.client.post("/jobs/placement-plan", json=plan_req, headers=alice)
    assert plan.status_code == 200, plan.text
    assert plan.json()["decision"]["schedulable"] is False
    assert plan.json()["decision"]["pending_reason"] == "POLICY"
    assert plan.json()["decision"]["unmet_requirements"]["pool_access_denied"] == 1

    # Submit the job -> stays PENDING with POLICY reason & emits group.pending_reason_changed once
    job_resp = api.client.post("/jobs", json=plan_req, headers=alice)
    assert job_resp.status_code == 201, job_resp.text
    job_id = job_resp.json()["id"]

    assert api.schedule().assigned == 0
    assert api.schedule().assigned == 0  # second tick with same reason must NOT emit duplicate event

    job_detail = api.job(alice, job_id)
    assert job_detail["pending_reason"] == "POLICY"
    assert job_detail["last_schedule_attempt_at"] is not None

    explain = api.client.get(f"/jobs/{job_id}/placement", headers=alice)
    assert explain.status_code == 200, explain.text
    assert explain.json()["groups"][0]["pending_reason"] == "POLICY"
    assert explain.json()["groups"][0]["pending_histogram"]["pool_access_denied"] == 1

    with SessionLocal() as session:
        reason_events = (
            session.query(OutboxEvent)
            .filter(OutboxEvent.topic == job_topic(job_id))
            .all()
        )
        changed_events = [e for e in reason_events if e.payload.get("type") == "group.pending_reason_changed"]
        assert len(changed_events) == 1
        assert changed_events[0].payload["pending_reason"] == "POLICY"

    # Now bob grants alice access to the pool -> dry-run succeeds and scheduler places the job!
    grant = api.client.post(f"/pools/{pool['id']}/access", json={"user_id": alice_id}, headers=bob)
    assert grant.status_code == 201, grant.text

    plan_after = api.client.post("/jobs/placement-plan", json=plan_req, headers=alice)
    assert plan_after.status_code == 200
    assert plan_after.json()["decision"]["schedulable"] is True
    assert plan_after.json()["decision"]["matched_pool"] == "training-h100"

    assert api.schedule().assigned == 1
    job_after = api.job(alice, job_id)
    assert job_after["pending_reason"] is None
    assert job_after["tasks"][0]["attempt_list"][0]["server_id"] == node["id"]
    assert admin is not None


def test_credits_and_quota_pending_reasons_reported_by_reconciler(api, monkeypatch):
    alice = api.user("alice")
    bob = api.user("bob")
    api.server(bob, shared=True, capabilities=["blender-render"])
    model = api.blend_model(alice)

    # Enable billing with 0 credits for alice -> reconciler reports CREDITS
    billed_settings = replace(config.get_settings(), billing=True)
    monkeypatch.setattr("xgpu.scheduling.reconciler.get_settings", lambda: billed_settings)
    monkeypatch.setattr("xgpu.billing.service.get_settings", lambda: billed_settings)
    monkeypatch.setattr("xgpu.scheduling.planner.get_settings", lambda: billed_settings)

    job_resp = api.client.post(
        "/jobs",
        json={"workload_type": "blender-render", "params": {"model_id": model["id"], "frame_start": 1, "frame_end": 1}},
        headers=alice,
    )
    assert job_resp.status_code == 201
    job_id = job_resp.json()["id"]

    assert api.schedule().assigned == 0
    assert api.job(alice, job_id)["pending_reason"] == "CREDITS"

    explain = api.client.get(f"/jobs/{job_id}/placement", headers=alice).json()
    assert explain["groups"][0]["live_decision"]["pending_reason"] == "CREDITS"
    assert explain["groups"][0]["live_decision"]["credits_blocked"] is True


def test_create_pool_from_detected_fabric_assigns_nodes_atomically(api):
    alice = api.user("alice")
    bob = api.user("bob")
    n1 = api.server(alice, capabilities=("pytorch-ddp", "inference-server"))
    n2 = api.server(alice, capabilities=("pytorch-ddp", "inference-server"))
    bobs = api.server(bob, capabilities=("pytorch-ddp",))

    for node, ip in ((n1, "192.168.18.227"), (n2, "192.168.18.228")):
        r = api.client.put(
            "/agent/v1/self",
            json={
                "site": "home-lab",
                "network_interfaces": [
                    {
                        "name": "Wi-Fi",
                        "ip": ip,
                        "cidr": f"{ip}/24",
                        "subnet": "192.168.18.0/24",
                        "kind": "wifi",
                        "speed_mbps": 866,
                        "is_private": True,
                    }
                ],
            },
            headers=node["agent"],
        )
        assert r.status_code == 200, r.text

    # Unauthorized server_id rolls back cleanly (pool is NOT created)
    denied = api.client.post(
        "/pools",
        json={"name": "home-lan-denied", "server_ids": [n1["id"], bobs["id"]]},
        headers=alice,
    )
    assert denied.status_code == 403
    assert all(p["name"] != "home-lan-denied" for p in api.client.get("/pools", headers=alice).json())

    # Invalid preferred_subnet is rejected (422)
    bad_cidr = api.client.post(
        "/pools",
        json={"name": "home-lan-bad", "server_ids": [n1["id"]], "preferred_subnet": "not-a-cidr"},
        headers=alice,
    )
    assert bad_cidr.status_code == 422

    # Atomic creation from detected fabric assigns both servers & pins preferred_subnet
    created = api.client.post(
        "/pools",
        json={
            "name": "home-lan-192-168-18",
            "description": "Created from 192.168.18.0/24",
            "workload_kind": "training",
            "region": "home-lab",
            "labels": {"fabric.subnet": "192.168.18.0/24", "fabric.kind": "wifi"},
            "server_ids": [n1["id"], n2["id"], n1["id"]],
            "preferred_subnet": "192.168.18.0/24",
        },
        headers=alice,
    )
    assert created.status_code == 201, created.text
    pool = created.json()
    assert pool["server_ids"] == sorted([n1["id"], n2["id"]])

    # Servers and /servers/networks reflect the new pool_name and preferred_subnet
    for node in (n1, n2):
        srv = api.client.get(f"/servers/{node['id']}", headers=alice).json()
        assert srv["pool_id"] == pool["id"]
        assert srv["pool_name"] == "home-lan-192-168-18"
        assert srv["preferred_subnet"] == "192.168.18.0/24"

    nets = api.client.get("/servers/networks", headers=alice).json()
    fab = next(f for f in nets["fabrics"] if f["subnet"] == "192.168.18.0/24")
    assert fab["pool_names"] == ["home-lan-192-168-18"]
    assert all(m["pool_name"] == "home-lan-192-168-18" for m in fab["members"])


def test_merge_and_auto_merge_new_nodes_into_existing_fabric_pool(api):
    alice = api.user("alice")
    bob = api.user("bob")
    n1 = api.server(alice, capabilities=("pytorch-ddp",))
    n2 = api.server(alice, capabilities=("pytorch-ddp",))
    n3_auto = api.server(alice, capabilities=("pytorch-ddp",))
    n4_other_nat = api.server(alice, capabilities=("pytorch-ddp",))
    n5_bob = api.server(bob, capabilities=("pytorch-ddp",))

    def report_nic(node, ip, *, public_ip):
        r = api.client.put(
            "/agent/v1/self",
            json={
                "network_interfaces": [
                    {
                        "name": "Ethernet",
                        "ip": ip,
                        "cidr": f"{ip}/24",
                        "subnet": "192.168.18.0/24",
                        "kind": "ethernet",
                        "speed_mbps": 1000,
                        "is_private": True,
                    }
                ],
            },
            headers={**node["agent"], "X-Forwarded-For": public_ip},
        )
        assert r.status_code == 200, r.text
        return r.json()

    report_nic(n1, "192.168.18.10", public_ip="31.130.98.38")
    report_nic(n2, "192.168.18.11", public_ip="31.130.98.38")

    # Create pool initially with n1 only, with fabric auto-merge disabled first -> n2 stays unassigned
    pool_manual = api.client.post(
        "/pools",
        json={
            "name": "home-fabric-pool",
            "labels": {
                "fabric.subnet": "192.168.18.0/24",
                "fabric.location": "nat:31.130.98.38",
                "fabric.auto_merge": "false",
            },
            "server_ids": [n1["id"]],
        },
        headers=alice,
    ).json()

    nets_before = api.client.get("/servers/networks", headers=alice).json()
    fab_before = next(f for f in nets_before["fabrics"] if f["subnet"] == "192.168.18.0/24")
    assert fab_before["pools"] == [
        {
            "id": pool_manual["id"],
            "name": "home-fabric-pool",
            "member_count": 1,
            "server_ids": [n1["id"]],
            "auto_merge": False,
        }
    ]
    assert fab_before["unassigned_server_ids"] == [n2["id"]]
    assert fab_before["all_assigned"] is False

    # Manual merge via POST /pools/{id}/nodes merges n2 cleanly (and rejects Bob's node)
    assert (
        api.client.post(
            f"/pools/{pool_manual['id']}/nodes",
            json={"server_ids": [n5_bob["id"]]},
            headers=alice,
        ).status_code
        == 403
    )
    merged = api.client.post(
        f"/pools/{pool_manual['id']}/nodes",
        json={"server_ids": [n2["id"]], "preferred_subnet": "192.168.18.0/24"},
        headers=alice,
    )
    assert merged.status_code == 200, merged.text
    assert merged.json()["server_ids"] == sorted([n1["id"], n2["id"]])

    # Enable fabric.auto_merge=true + fabric.pin_subnet=true on the pool
    upd = api.client.put(
        f"/pools/{pool_manual['id']}",
        json={
            "labels": {
                "fabric.subnet": "192.168.18.0/24",
                "fabric.location": "nat:31.130.98.38",
                "fabric.auto_merge": "true",
                "fabric.pin_subnet": "true",
            }
        },
        headers=alice,
    )
    assert upd.status_code == 200, upd.text

    # 1. Alice's new node joining the SAME (nat:31.130.98.38, 192.168.18.0/24) auto-merges!
    r3 = report_nic(n3_auto, "192.168.18.12", public_ip="31.130.98.38")
    assert r3["pool_id"] == pool_manual["id"]
    assert r3["pool_name"] == "home-fabric-pool"
    assert api.client.get(f"/servers/{n3_auto['id']}", headers=alice).json()["preferred_subnet"] == "192.168.18.0/24"

    # 2. Alice's node behind a DIFFERENT NAT IP with same RFC1918 subnet must NOT collide/merge!
    r4 = report_nic(n4_other_nat, "192.168.18.13", public_ip="203.0.113.99")
    assert r4["pool_id"] is None

    # 3. Bob's node on the same NAT/subnet must NOT merge into Alice's pool!
    r5 = report_nic(n5_bob, "192.168.18.14", public_ip="31.130.98.38")
    assert r5["pool_id"] is None


def test_remove_node_from_pool_and_merge_pools_with_network_summary(api):
    alice = api.user("alice")
    bob = api.user("bob")
    n1 = api.server(alice, capabilities=("pytorch-ddp",))
    n2 = api.server(alice, capabilities=("pytorch-ddp",))
    n3 = api.server(alice, capabilities=("pytorch-ddp",))

    for node, ip in ((n1, "10.10.0.10"), (n2, "10.10.0.11"), (n3, "10.10.0.12")):
        r = api.client.put(
            "/agent/v1/self",
            json={
                "site": "lab-1",
                "network_interfaces": [
                    {
                        "name": "eth0",
                        "ip": ip,
                        "cidr": f"{ip}/24",
                        "subnet": "10.10.0.0/24",
                        "kind": "ethernet",
                        "speed_mbps": 10000,
                        "is_private": True,
                    }
                ],
            },
            headers=node["agent"],
        )
        assert r.status_code == 200, r.text

    p1 = api.client.post(
        "/pools",
        json={"name": "lab-pool-a", "workload_kind": "training", "region": "lab-1", "server_ids": [n1["id"], n2["id"]]},
        headers=alice,
    ).json()
    p2 = api.client.post(
        "/pools",
        json={"name": "lab-pool-b", "workload_kind": "training", "region": "lab-1", "server_ids": [n3["id"]]},
        headers=alice,
    ).json()

    # Enriched pool response includes member nodes and detected fabrics
    fetched = api.client.get(f"/pools/{p1['id']}", headers=alice).json()
    assert [n["id"] for n in fetched["nodes"]] == sorted([n1["id"], n2["id"]])
    assert len(fetched["fabrics"]) == 1 and fetched["fabrics"][0]["subnet"] == "10.10.0.0/24"

    # Network groups detects all 3 nodes are assigned across 2 pools (all_assigned=True)
    nets = api.client.get("/servers/networks", headers=alice).json()
    fab = next(f for f in nets["fabrics"] if f["subnet"] == "10.10.0.0/24")
    assert fab["all_assigned"] is True
    assert fab["unassigned_server_ids"] == []
    assert len(fab["pools"]) == 2

    # Bob cannot eject a node or merge Alice's pools
    assert api.client.delete(f"/pools/{p1['id']}/nodes/{n2['id']}", headers=bob).status_code == 403
    assert api.client.post(f"/pools/{p1['id']}/merge", json={"source_pool_id": p2["id"]}, headers=bob).status_code == 403

    # Alice ejects n2 -> n2 becomes unassigned/standalone in network groups
    after_eject = api.client.delete(f"/pools/{p1['id']}/nodes/{n2['id']}", headers=alice)
    assert after_eject.status_code == 200, after_eject.text
    assert after_eject.json()["server_ids"] == [n1["id"]]
    # Ejecting again fails cleanly (422)
    assert api.client.delete(f"/pools/{p1['id']}/nodes/{n2['id']}", headers=alice).status_code == 422

    nets2 = api.client.get("/servers/networks", headers=alice).json()
    fab2 = next(f for f in nets2["fabrics"] if f["subnet"] == "10.10.0.0/24")
    assert fab2["all_assigned"] is False
    assert fab2["unassigned_server_ids"] == [n2["id"]]

    # Self-merge rejected (422)
    assert api.client.post(f"/pools/{p1['id']}/merge", json={"source_pool_id": p1["id"]}, headers=alice).status_code == 422

    # Merge lab-pool-b into lab-pool-a -> n3 moves to lab-pool-a and lab-pool-b is deleted
    merged = api.client.post(
        f"/pools/{p1['id']}/merge",
        json={"source_pool_id": p2["id"], "delete_source": True},
        headers=alice,
    )
    assert merged.status_code == 200, merged.text
    assert merged.json()["server_ids"] == sorted([n1["id"], n3["id"]])
    assert api.client.get(f"/pools/{p2['id']}", headers=alice).status_code == 404
