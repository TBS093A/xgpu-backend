"""Placement policy values: taints, tolerations, pool constraints and the placement decision.

Pure value objects of ``xgpu.scheduling.selectors``; no database. Job submission, the reconciler,
dry-run planning and the API all parse and print these, so parsing and matching are pinned here.
"""

from __future__ import annotations

import pytest

from xgpu.scheduling.resources import ResourceRequest
from xgpu.scheduling.selectors import (
    NO_PLACEMENT,
    PendingReason,
    PlacementConstraints,
    PlacementDecision,
    PoolWorkloadKind,
    Taint,
    TaintEffect,
    Toleration,
    parse_taints,
)

NO = TaintEffect.NO_SCHEDULE
PREFER = TaintEffect.PREFER_NO_SCHEDULE

# --- Taints -------------------------------------------------------------------------------------


def test_a_taint_is_normalised():
    taint = Taint(key=" gpu ", value=5, effect="PreferNoSchedule")

    assert (taint.key, taint.value, taint.effect) == ("gpu", "5", PREFER)
    assert Taint(key="gpu").effect is NO
    assert Taint(key="gpu").value is None


@pytest.mark.parametrize("key", ["", "   "])
def test_a_taint_needs_a_key(key):
    with pytest.raises(ValueError, match="taint key must not be empty"):
        Taint(key=key)


def test_a_taint_round_trips_through_a_dict():
    assert Taint(key="gpu").to_dict() == {"key": "gpu", "effect": "NoSchedule"}
    full = Taint(key="gpu", value="a100", effect=PREFER)
    assert full.to_dict() == {"key": "gpu", "effect": "PreferNoSchedule", "value": "a100"}
    assert Taint.from_dict(full.to_dict()) == full
    assert Taint.from_dict({"key": "gpu"}) == Taint(key="gpu", effect=NO)
    assert Taint.from_dict({"key": "gpu", "effect": None}).effect is NO


def test_a_taint_must_be_an_object_with_a_key():
    with pytest.raises(ValueError, match="taint must be an object"):
        Taint.from_dict(["gpu"])
    with pytest.raises(ValueError, match="taint key must not be empty"):
        Taint.from_dict({})


def test_stored_taints_skip_entries_that_do_not_parse():
    assert parse_taints(None) == ()
    assert parse_taints(
        [{"key": "a"}, "junk", {"key": ""}, {"key": "b", "effect": "Sometimes"}, {"key": "c", "value": 1}]
    ) == (Taint(key="a"), Taint(key="c", value="1"))


# --- Tolerations --------------------------------------------------------------------------------


def test_a_toleration_is_normalised():
    tol = Toleration(key=" gpu ", operator=" Exists ", value=7, effect="NoSchedule")

    assert (tol.key, tol.operator, tol.value, tol.effect) == ("gpu", "Exists", "7", NO)
    assert Toleration(key="gpu", operator=None).operator == "Equal"
    assert Toleration(key="gpu").operator == "Equal"
    assert Toleration(key="gpu").effect is None


def test_a_toleration_needs_a_known_operator_and_a_key_unless_it_matches_any():
    with pytest.raises(ValueError, match="toleration operator must be 'Equal' or 'Exists'"):
        Toleration(key="gpu", operator="In")
    with pytest.raises(ValueError, match="toleration key may only be empty when operator is 'Exists'"):
        Toleration(key=" ")
    assert Toleration(key="", operator="Exists").key == ""


@pytest.mark.parametrize(
    ("tol", "taint", "tolerated"),
    [
        (Toleration(key="gpu", value="a100"), Taint(key="gpu", value="a100"), True),
        (Toleration(key="gpu", value="a100"), Taint(key="gpu", value="h100"), False),
        (Toleration(key="gpu", value="a100"), Taint(key="cpu", value="a100"), False),
        (Toleration(key="gpu"), Taint(key="gpu"), True),
        (Toleration(key="gpu", operator="Exists"), Taint(key="gpu", value="any"), True),
        (Toleration(key="gpu", operator="Exists"), Taint(key="cpu"), False),
        (Toleration(key="", operator="Exists"), Taint(key="cpu", value="x", effect=PREFER), True),
        (Toleration(key="gpu", effect=PREFER), Taint(key="gpu", effect=NO), False),
        (Toleration(key="gpu", effect=NO), Taint(key="gpu", effect=NO), True),
        (Toleration(key="", operator="Exists", effect=NO), Taint(key="gpu", effect=PREFER), False),
    ],
)
def test_which_taints_a_toleration_tolerates(tol, taint, tolerated):
    assert tol.tolerates(taint) is tolerated


def test_a_toleration_round_trips_through_a_dict():
    assert Toleration(key="gpu").to_dict() == {"key": "gpu", "operator": "Equal"}
    full = Toleration(key="gpu", operator="Equal", value="a100", effect=PREFER)
    assert full.to_dict() == {"key": "gpu", "operator": "Equal", "value": "a100", "effect": "PreferNoSchedule"}
    assert Toleration.from_dict(full.to_dict()) == full
    assert Toleration.from_dict({"operator": "Exists"}) == Toleration(key="", operator="Exists")
    assert Toleration.from_dict({"key": "gpu", "effect": ""}).effect is None
    with pytest.raises(ValueError, match="toleration must be an object"):
        Toleration.from_dict("gpu")


# --- Placement constraints ----------------------------------------------------------------------


def test_placement_values_are_cleaned():
    pc = PlacementConstraints(
        pool=" gpu-a ",
        fallback_pools=[" b ", "", "c"],
        region=" eu ",
        workload_kind="TRAINING",
        node_selector={" zone ": " eu-1 ", "disk": "ssd"},
        accelerator_vendor=" NVIDIA ",
        accelerator_models=[" A100 ", " ", "H100"],
        tolerations=[Toleration(key="gpu")],
    )

    assert pc.pool == "gpu-a"
    assert pc.fallback_pools == ("b", "c")
    assert pc.region == "eu"
    assert pc.workload_kind is PoolWorkloadKind.TRAINING
    assert pc.node_selector == (("disk", "ssd"), ("zone", "eu-1"))
    assert pc.accelerator_vendor == "nvidia"
    assert pc.accelerator_models == ("A100", "H100")
    assert pc.tolerations == (Toleration(key="gpu"),)


def test_blank_values_mean_unset():
    pc = PlacementConstraints(pool="  ", region=" ", accelerator_vendor=" ")

    assert (pc.pool, pc.region, pc.accelerator_vendor) == (None, None, None)
    assert pc.is_empty


def test_a_node_selector_may_also_be_a_list_of_pairs():
    pc = PlacementConstraints(node_selector=[(" zone ", " eu "), ("disk", "ssd")])

    assert pc.node_selector == (("disk", "ssd"), ("zone", "eu"))


def test_an_enum_workload_kind_is_kept():
    assert PlacementConstraints(workload_kind=PoolWorkloadKind.RENDER).workload_kind is PoolWorkloadKind.RENDER


@pytest.mark.parametrize(
    "field",
    [
        {"pool": "a"},
        {"fallback_pools": ("b",)},
        {"region": "eu"},
        {"workload_kind": PoolWorkloadKind.INFERENCE},
        {"node_selector": (("zone", "eu"),)},
        {"accelerator_vendor": "amd"},
        {"accelerator_models": ("A100",)},
        {"tolerations": (Toleration(key="gpu"),)},
    ],
)
def test_any_one_constraint_makes_placement_non_empty(field):
    assert NO_PLACEMENT.is_empty
    assert not PlacementConstraints(**field).is_empty


def test_pools_are_tried_primary_first_then_each_fallback_once():
    assert NO_PLACEMENT.pool_attempt_order() == [None]
    assert PlacementConstraints(fallback_pools=("b",)).pool_attempt_order() == [None]
    pc = PlacementConstraints(pool="a", fallback_pools=("b", "a", "c", "b"))
    assert pc.pool_attempt_order() == ["a", "b", "c"]


def test_placement_accelerators_merge_into_the_resource_request():
    req = ResourceRequest(accelerator_models=("A100", "H100"))

    assert NO_PLACEMENT.effective_requirements(req) is req
    assert PlacementConstraints(accelerator_vendor="nvidia").effective_requirements(req).accelerator_vendor == "nvidia"
    own = ResourceRequest(accelerator_vendor="amd")
    assert PlacementConstraints(accelerator_vendor="nvidia").effective_requirements(own) is own

    narrowed = PlacementConstraints(accelerator_models=("h100", "L40")).effective_requirements(req)
    assert narrowed.accelerator_models == ("H100",)  # both set: intersection, in the request's order
    disjoint = PlacementConstraints(accelerator_models=("L40",)).effective_requirements(req)
    assert disjoint.accelerator_models == ("L40",)  # nothing in common: the placement decides
    plain = PlacementConstraints(accelerator_models=("L40",)).effective_requirements(ResourceRequest())
    assert plain.accelerator_models == ("L40",)
    same = PlacementConstraints(accelerator_models=("A100", "H100")).effective_requirements(req)
    assert same is req


def test_placement_tolerates_a_taint_when_any_toleration_does():
    pc = PlacementConstraints(tolerations=(Toleration(key="a"), Toleration(key="b")))

    assert pc.tolerates(Taint(key="b")) is True
    assert pc.tolerates(Taint(key="c")) is False
    assert NO_PLACEMENT.tolerates(Taint(key="a")) is False


FULL = {
    "pool": "gpu-a",
    "fallback_pools": ["gpu-b"],
    "region": "eu",
    "workload_kind": "training",
    "node_selector": {"disk": "ssd"},
    "accelerator_vendor": "nvidia",
    "accelerator_models": ["A100"],
    "tolerations": [{"key": "gpu", "operator": "Equal"}],
}


def test_placement_round_trips_through_a_dict():
    pc = PlacementConstraints.from_dict(FULL)

    assert pc.to_dict() == FULL
    assert PlacementConstraints.from_dict(pc.to_dict()) == pc
    assert NO_PLACEMENT.to_dict() == {}


@pytest.mark.parametrize("raw", [None, {}])
def test_no_placement_parses_to_the_shared_empty_value(raw):
    assert PlacementConstraints.from_dict(raw) is NO_PLACEMENT


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (["gpu-a"], "placement must be an object"),
        ({"node_selector": ["disk=ssd"]}, "node_selector must be a key/value object"),
        ({"tolerations": {"key": "gpu"}}, "tolerations must be a list"),
    ],
)
def test_malformed_placement_is_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        PlacementConstraints.from_dict(raw)


def test_gpu_labels_in_the_node_selector_become_accelerator_constraints():
    pc = PlacementConstraints.from_dict(
        {
            "accelerator_models": "A100",
            "node_selector": {" gpu.model ": " H100 ", "gpu.vendor": "NVIDIA", " zone ": " eu "},
        }
    )

    assert pc.accelerator_models == ("A100", "H100")
    assert pc.accelerator_vendor == "nvidia"
    assert pc.node_selector == (("zone", "eu"),)


def test_an_explicit_vendor_wins_over_the_gpu_vendor_label_and_models_are_deduplicated():
    pc = PlacementConstraints.from_dict(
        {
            "accelerator_vendor": "amd",
            "accelerator_models": ["MI300", "MI300"],
            "node_selector": {"gpu.vendor": "nvidia", "gpu.model": "MI300"},
        }
    )

    assert pc.accelerator_vendor == "amd"
    assert pc.accelerator_models == ("MI300",)
    assert pc.node_selector == (("gpu.vendor", "nvidia"),)  # the label then stays a plain node label


def test_empty_gpu_labels_stay_plain_selector_entries():
    pc = PlacementConstraints.from_dict({"node_selector": {"gpu.model": "", "gpu.vendor": ""}})

    assert pc.accelerator_models == ()
    assert pc.accelerator_vendor is None
    assert pc.node_selector == (("gpu.model", ""), ("gpu.vendor", ""))


# --- Placement decision -------------------------------------------------------------------------


def test_a_default_decision_prints_every_field():
    assert PlacementDecision(schedulable=False).to_dict() == {
        "schedulable": False,
        "chosen_server_ids": [],
        "chosen_site": None,
        "matched_pool": None,
        "used_fallback": False,
        "pending_reason": None,
        "detail": None,
        "unmet_requirements": {},
        "evaluated_nodes": 0,
        "eligible_nodes": 0,
        "quota_blocked": False,
        "credits_blocked": False,
        "gang_size": 1,
    }


def test_a_full_decision_prints_its_values_with_sorted_requirements():
    decision = PlacementDecision(
        schedulable=True,
        chosen_server_ids=(3, 1),
        chosen_site="eu-1",
        matched_pool="gpu-b",
        used_fallback=True,
        pending_reason=PendingReason.GPU_COUNT,
        detail="needs 2",
        unmet_requirements={"ram_mb": 1, "gpus": 2},
        evaluated_nodes=5,
        eligible_nodes=2,
        quota_blocked=True,
        credits_blocked=True,
        gang_size=2,
    )

    out = decision.to_dict()

    assert out == {
        "schedulable": True,
        "chosen_server_ids": [3, 1],
        "chosen_site": "eu-1",
        "matched_pool": "gpu-b",
        "used_fallback": True,
        "pending_reason": "GPU_COUNT",
        "detail": "needs 2",
        "unmet_requirements": {"gpus": 2, "ram_mb": 1},
        "evaluated_nodes": 5,
        "eligible_nodes": 2,
        "quota_blocked": True,
        "credits_blocked": True,
        "gang_size": 2,
    }
    assert list(out["unmet_requirements"]) == ["gpus", "ram_mb"]
