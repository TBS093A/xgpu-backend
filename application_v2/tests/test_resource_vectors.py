"""Resource vectors: what a node reports, what a task asks for, and which GPUs it gets.

Pure value objects of ``xgpu.scheduling.resources``; no database. Admission, placement,
preemption and the agent wire format all read these, so each parse and boundary is pinned here.
"""

from __future__ import annotations

import pytest

from xgpu.scheduling.resources import (
    GPUDevice,
    ResourceCapacity,
    ResourceRequest,
    parse_cpu_cores,
    parse_gpu_devices,
    parse_ram_mb,
)

# --- RAM reported by an agent -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "mib"),
    [
        (None, 0),
        (512, 512),
        (512.9, 512),
        (-5, 0),
        ("2048", 2048),  # no unit: MiB
        ("0", 0),
        ("65536MiB", 65536),
        ("65536 mb", 65536),
        ("100m", 100),
        (" 64 GB ", 65536),
        ("64.0gb", 65536),
        ("2GiB", 2048),
        ("1.5g", 1536),
        ("1.9999g", 2048),  # rounded, not truncated
        ("0GB", 0),
        ("2048k", 2),
        ("2048KB", 2),
        ("2048 KiB", 2),
        ("1023k", 0),
        ("1t", 1048576),
        ("1TB", 1048576),
        ("1TiB", 1048576),
        ("0.0000019t", 2),  # 1.99 MiB, rounded
        ("0t", 0),
        ("lots", 0),
        ("-5GB", 0),
        ("64 PB", 0),
    ],
)
def test_ram_strings_are_read_as_mib(raw, mib):
    assert parse_ram_mb(raw) == mib


# --- CPU reported by an agent -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "cores"),
    [
        (None, 0.0),
        (4, 4.0),
        (2.5, 2.5),
        (-2, 0.0),
        ("8", 0.0),  # only numbers and dicts are understood
        ({}, 0.0),
        ({"logical_cores": 16, "cores": 8}, 16.0),  # logical cores win
        ({"cores": 8, "count": 4}, 8.0),
        ({"count": 4, "cpus": 2}, 4.0),
        ({"cpus": 2}, 2.0),
        ({"logical_cores": None, "cores": 6}, 6.0),
        ({"logical_cores": "many", "cores": 6}, 6.0),  # unreadable value: try the next key
        ({"logical_cores": [1], "cores": 6}, 6.0),
        ({"cores": "12"}, 12.0),
        ({"cores": 0}, 0.0),
        ({"cores": -3}, 0.0),
        ({"threads": 64}, 0.0),
    ],
)
def test_cpu_reports_are_read_as_logical_cores(raw, cores):
    assert parse_cpu_cores(raw) == cores


# --- GPU inventory ------------------------------------------------------------------------------


def test_no_inventory_means_no_gpus():
    assert parse_gpu_devices(7, None) == ()
    assert parse_gpu_devices(7, []) == ()


def test_a_full_gpu_entry_is_read_as_reported():
    devices = parse_gpu_devices(
        7,
        [{"index": "3", "uuid": "  GPU-abc  ", "name": "  RTX 4090 ", "memory": "24576.7", "vendor": " NVIDIA "}],
    )

    assert devices == (GPUDevice(uuid="GPU-abc", index=3, name="RTX 4090", memory_mb=24576, vendor="nvidia"),)


def test_missing_fields_get_defaults_scoped_to_the_server_and_position():
    devices = parse_gpu_devices(7, ["not-a-gpu", {}, {"index": "x", "memory": "lots"}, {"memory": -5}])

    assert devices == (
        GPUDevice(uuid="gpu-7-1", index=1, name="GPU", memory_mb=0, vendor="nvidia"),
        GPUDevice(uuid="gpu-7-2", index=2, name="GPU", memory_mb=0, vendor="nvidia"),
        GPUDevice(uuid="gpu-7-3", index=3, name="GPU", memory_mb=0, vendor="nvidia"),
    )


def test_a_repeated_uuid_is_made_unique_by_position():
    devices = parse_gpu_devices(7, [{"uuid": "GPU-a"}, {"uuid": "GPU-a"}, {"index": 0}, {"index": 0}])

    assert [d.uuid for d in devices] == ["GPU-a", "GPU-a-1", "gpu-7-0", "gpu-7-0-3"]


# --- What a task asks for -----------------------------------------------------------------------


def test_a_default_request_is_one_gpu():
    req = ResourceRequest()

    assert (req.gpu, req.gpu_count, req.effective_gpu_count) == (True, 1, 1)
    assert ResourceRequest(gpu=False).gpu_count == 0


@pytest.mark.parametrize(
    ("gpu", "count", "expected"),
    [(True, 0, False), (False, 2, True), (False, 0, False), (True, 2, True)],
)
def test_an_explicit_gpu_count_decides_whether_a_gpu_is_needed(gpu, count, expected):
    req = ResourceRequest(gpu=gpu, gpu_count=count)

    assert req.gpu is expected
    assert req.effective_gpu_count == count


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("gpu_count", "gpu_count must be >= 0"),
        ("min_gpu_memory_mb", "min_gpu_memory_mb must be >= 0"),
        ("cpu_cores", "cpu_cores must be >= 0"),
        ("ram_mb", "ram_mb must be >= 0"),
    ],
)
def test_negative_amounts_are_rejected_and_zero_is_not(field, message):
    with pytest.raises(ValueError, match=message):
        ResourceRequest(**{field: -1})
    ResourceRequest(**{field: 0})


def test_model_lists_become_tuples_and_the_vendor_is_normalised():
    req = ResourceRequest(
        accelerator_vendor=" NVIDIA ", accelerator_models=["A100"], preferred_accelerator_models=["H100"]
    )

    assert req.accelerator_vendor == "nvidia"
    assert req.accelerator_models == ("A100",)
    assert req.preferred_accelerator_models == ("H100",)
    assert ResourceRequest(accelerator_vendor="  ").accelerator_vendor is None


def test_the_wire_format_lists_every_field():
    req = ResourceRequest(
        gpu_count=2,
        min_gpu_memory_mb=16000,
        cpu_cores=4.5,
        ram_mb=8192,
        accelerator_vendor="nvidia",
        accelerator_models=("A100",),
        preferred_accelerator_models=("H100",),
    )

    assert req.to_wire() == {
        "gpu": True,
        "gpu_count": 2,
        "min_gpu_memory_mb": 16000,
        "cpu_cores": 4.5,
        "ram_mb": 8192,
        "accelerator_vendor": "nvidia",
        "accelerator_models": ["A100"],
        "preferred_accelerator_models": ["H100"],
    }
    assert ResourceRequest(gpu=False).to_wire()["gpu_count"] == 0


# --- Which GPU matches --------------------------------------------------------------------------

RTX = GPUDevice(uuid="g0", index=0, name="NVIDIA GeForce RTX 4090", memory_mb=24000)


def test_a_gpu_matches_when_it_has_at_least_the_memory_asked_for():
    assert RTX.matches(ResourceRequest()) is True
    assert RTX.matches(ResourceRequest(min_gpu_memory_mb=24000)) is True
    assert RTX.matches(ResourceRequest(min_gpu_memory_mb=24001)) is False


def test_vendor_and_models_match_case_insensitively():
    upper = GPUDevice(uuid="g1", index=1, name="RTX 4090", memory_mb=24000, vendor="NVIDIA")

    assert upper.matches(ResourceRequest(accelerator_vendor="nvidia")) is True
    assert RTX.matches(ResourceRequest(accelerator_vendor="amd")) is False
    assert RTX.matches(ResourceRequest(accelerator_models=("rtx 4090",))) is True
    assert RTX.matches(ResourceRequest(accelerator_models=("A100",))) is False
    assert RTX.matches(ResourceRequest(accelerator_models=("A100", "4090"))) is True  # any of them


def test_a_preference_needs_a_listed_model():
    assert RTX.matches_preference(ResourceRequest()) is False
    assert RTX.matches_preference(ResourceRequest(preferred_accelerator_models=("rtx 4090",))) is True
    assert RTX.matches_preference(ResourceRequest(preferred_accelerator_models=("A100", "4090"))) is True
    assert RTX.matches_preference(ResourceRequest(preferred_accelerator_models=("A100",))) is False


# --- Capacity of a node -------------------------------------------------------------------------


def _gpu(uuid: str, index: int, memory: int, name: str = "RTX 4090") -> GPUDevice:
    return GPUDevice(uuid=uuid, index=index, name=name, memory_mb=memory)


def test_the_largest_free_gpu_memory():
    assert ResourceCapacity().max_free_gpu_memory_mb == 0
    gpus = (_gpu("a", 0, 8000), _gpu("b", 1, 24000))
    assert ResourceCapacity(gpus=gpus, free_gpus=gpus).max_free_gpu_memory_mb == 24000


def test_gpus_are_chosen_preferred_first_then_smallest_then_lowest_index():
    a100 = _gpu("d", 3, 80000, name="A100")
    big = _gpu("c", 2, 48000)
    small_hi = _gpu("b", 1, 16000)
    small_lo = _gpu("a", 0, 16000)
    twin = _gpu("e", 0, 16000)
    free = (a100, big, small_hi, small_lo, twin)
    cap = ResourceCapacity(gpus=free, free_gpus=free)

    assert cap.select_gpus(ResourceRequest(gpu=False)) == ()
    assert cap.select_gpus(ResourceRequest(gpu_count=3)) == (small_lo, twin, small_hi)
    assert cap.select_gpus(ResourceRequest(gpu_count=2, preferred_accelerator_models=("A100",))) == (a100, small_lo)
    assert cap.select_gpus(ResourceRequest(gpu_count=1, min_gpu_memory_mb=40000)) == (big,)
    assert cap.select_gpus(ResourceRequest(gpu_count=5)) == (small_lo, twin, small_hi, big, a100)
    assert cap.select_gpus(ResourceRequest(gpu_count=6)) is None
    assert cap.select_gpus(ResourceRequest(gpu_count=2, min_gpu_memory_mb=60000)) is None


def test_a_request_fits_when_cpu_ram_and_gpus_are_free():
    gpu = _gpu("a", 0, 24000)
    cap = ResourceCapacity(total_cpu_cores=8, free_cpu_cores=4.0, total_ram_mb=4096, free_ram_mb=1024, free_gpus=(gpu,))

    assert cap.fits(ResourceRequest(cpu_cores=4.0, ram_mb=1024)) is True
    assert cap.fits(ResourceRequest(cpu_cores=4.0000005)) is True  # float noise is tolerated
    assert cap.fits(ResourceRequest(cpu_cores=4.5)) is False
    assert cap.fits(ResourceRequest(ram_mb=1025)) is False
    assert cap.fits(ResourceRequest(gpu_count=2)) is False
    assert ResourceCapacity().fits(ResourceRequest(gpu=False)) is True


def test_reserving_takes_cpu_ram_and_the_named_gpus():
    gpus = (_gpu("a", 0, 1), _gpu("b", 1, 1), _gpu("c", 2, 1))
    cap = ResourceCapacity(total_cpu_cores=8, free_cpu_cores=6, total_ram_mb=4096, free_ram_mb=3000, gpus=gpus, free_gpus=gpus)

    after = cap.reserve(cpu_cores=2.5, ram_mb=1000, gpu_uuids=["b"])

    assert after == ResourceCapacity(
        total_cpu_cores=8, free_cpu_cores=3.5, total_ram_mb=4096, free_ram_mb=2000, gpus=gpus, free_gpus=(gpus[0], gpus[2])
    )
    drained = cap.reserve(cpu_cores=10, ram_mb=9999, gpu_uuids=())
    assert (drained.free_cpu_cores, drained.free_ram_mb) == (0.0, 0)
    ignored = cap.reserve(cpu_cores=-1, ram_mb=-1, gpu_uuids=())
    assert (ignored.free_cpu_cores, ignored.free_ram_mb) == (6, 3000)


def test_releasing_gives_back_resources_up_to_the_totals_in_device_order():
    gpus = (_gpu("a", 0, 1), _gpu("b", 1, 1), _gpu("c", 2, 1))
    cap = ResourceCapacity(total_cpu_cores=8, free_cpu_cores=3, total_ram_mb=4096, free_ram_mb=1000, gpus=gpus, free_gpus=(gpus[2],))

    after = cap.release(cpu_cores=2, ram_mb=500, gpu_uuids=("a",))

    assert after == ResourceCapacity(
        total_cpu_cores=8, free_cpu_cores=5, total_ram_mb=4096, free_ram_mb=1500, gpus=gpus, free_gpus=(gpus[0], gpus[2])
    )
    capped = cap.release(cpu_cores=100, ram_mb=100000, gpu_uuids=())
    assert (capped.free_cpu_cores, capped.free_ram_mb) == (8, 4096)
    ignored = cap.release(cpu_cores=-1, ram_mb=-1, gpu_uuids=())
    assert (ignored.free_cpu_cores, ignored.free_ram_mb) == (3, 1000)


def test_without_known_totals_release_is_not_capped():
    cap = ResourceCapacity(free_cpu_cores=1, free_ram_mb=10)

    after = cap.release(cpu_cores=2, ram_mb=20, gpu_uuids=())

    assert (after.free_cpu_cores, after.free_ram_mb) == (3, 30)
