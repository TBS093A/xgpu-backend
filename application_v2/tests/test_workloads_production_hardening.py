"""Production hardening tests for image-generation, pytorch-ddp, blender-synthetic, and video-encode."""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

from xgpu.workloads.blender_synthetic import BlenderSynthetic, BlenderSyntheticParams
from xgpu.workloads.pytorch_ddp import PytorchDdp, PytorchDdpParams
from xgpu.workloads.video_encode import EncodeDevice, VideoCodec, VideoEncode, VideoEncodeParams

GENERATE_SCRIPT = (
    Path(__file__).resolve().parents[1] / "xgpu" / "workloads" / "inference_scripts" / "generate.py"
)


def _load_generate_helpers(fake_torch) -> dict:
    tree = ast.parse(GENERATE_SCRIPT.read_text(encoding="utf-8"))
    want = {"_select_dtype", "_model_weight_bytes", "_should_use_cpu_offload", "_filter_supported_kwargs"}
    keep = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in want]
    ns: dict = {"os": os, "inspect": inspect, "torch": fake_torch}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(GENERATE_SCRIPT), "exec"), ns)
    return ns


def test_generate_dtype_offload_and_signature_filtering(tmp_path):
    fake_torch_ampere = SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        cuda=SimpleNamespace(
            get_device_capability=lambda idx: (8, 6),
            is_bf16_supported=lambda: True,
            mem_get_info=lambda idx: (4 * 1024**3, 6 * 1024**3),
        ),
    )
    fake_torch_maxwell = SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        cuda=SimpleNamespace(
            get_device_capability=lambda idx: (5, 0),
            is_bf16_supported=lambda: True,
            mem_get_info=lambda idx: (4 * 1024**3, 4 * 1024**3),
        ),
    )

    h_amp = _load_generate_helpers(fake_torch_ampere)
    h_max = _load_generate_helpers(fake_torch_maxwell)
    assert h_amp["_select_dtype"]("cuda") == "bf16"
    assert h_max["_select_dtype"]("cuda") == "fp16"  # pre-Ampere stays native fp16
    assert h_amp["_select_dtype"]("cpu") == "fp32"

    # Small model stays on GPU; huge model triggers VRAM-aware CPU offload
    small_dir = tmp_path / "small"
    (small_dir / "unet").mkdir(parents=True)
    (small_dir / "unet" / "model.safetensors").write_bytes(b"x" * 1024)
    assert h_amp["_model_weight_bytes"](str(small_dir)) == 1024
    assert h_amp["_should_use_cpu_offload"]("cuda", str(small_dir)) is False

    # Pipeline signature filtering drops unsupported negative_prompt cleanly (e.g. Flux)
    class _FluxLikePipe:
        def __call__(self, prompt, num_inference_steps=4, guidance_scale=0.0, width=512, height=512, generator=None):
            return None

    filtered = h_amp["_filter_supported_kwargs"](
        _FluxLikePipe(),
        {"prompt": "cat", "negative_prompt": "blurry", "num_inference_steps": 4, "width": 512},
    )
    assert "negative_prompt" not in filtered
    assert filtered["prompt"] == "cat"


def test_pytorch_ddp_sets_use_libuv_zero_and_supports_network_subnet():
    class _DummyStorage:
        def presign_get(self, key: str) -> str:
            return f"https://storage.local/{key}"

        def presign_post(self, prefix: str) -> dict:
            return {"url": "https://storage.local/upload", "fields": {"key": prefix}}

        def list(self, prefix: str) -> list[str]:
            return []

    params = PytorchDdpParams(code_dataset_id=1, entrypoint="train.py", nodes=2, network_subnet="10.0.10.0/24")
    job = SimpleNamespace(
        id="ddp-job-1234",
        user_id=1,
        params={
            **params.model_dump(mode="json"),
            "_code_prefix": "u1/code/",
            "_code_files": ["train.py"],
        },
    )
    peers = [
        SimpleNamespace(task=SimpleNamespace(rank=0), server=SimpleNamespace(id=4, address="10.0.10.1")),
        SimpleNamespace(task=SimpleNamespace(rank=1), server=SimpleNamespace(id=5, address="10.0.10.2")),
    ]
    ctx = SimpleNamespace(job=job, task=peers[0].task, attempt=SimpleNamespace(id=1), peers=peers, storage=_DummyStorage())
    assignment = PytorchDdp().build_assignment(ctx)
    assert assignment.env["USE_LIBUV"] == "0"
    assert assignment.env["XGPU_WORLD_SIZE"] == "2"
    assert assignment.env["XGPU_MASTER_ADDR"] == "10.0.10.1"
    assert assignment.network == {"mode": "site", "ports": [int(assignment.env["XGPU_MASTER_PORT"])]}
    assert assignment.command[:2] == ["python", "-c"]
    ast.parse(assignment.command[2])
    assert "c10d_rendezvous_backend" in assignment.command[2]
    assert "--rdzv-conf=is_host=true" in assignment.command[3:]

    ctx_rank1 = SimpleNamespace(job=job, task=peers[1].task, attempt=SimpleNamespace(id=2), peers=peers, storage=_DummyStorage())
    assignment_r1 = PytorchDdp().build_assignment(ctx_rank1)
    assert "--rdzv-conf=is_host=false" in assignment_r1.command[3:]


def test_torchrun_compat_snippet_preserves_tcpstore_type_for_isinstance(monkeypatch, tmp_path):
    import os
    import runpy
    import sys
    import types
    from pathlib import Path

    from xgpu.workloads.script_runner import TORCHRUN_COMPAT_SNIPPET

    class FakeTCPStore:
        def __init__(self, host, port, *args, use_libuv=True, **kwargs):
            if use_libuv:
                raise RuntimeError("use_libuv was requested but PyTorch was built without libuv support")
            self.host = host
            self.port = port
            self.use_libuv = use_libuv

    torch_mod = types.ModuleType("torch")
    dist_mod = types.ModuleType("torch.distributed")
    dist_mod.TCPStore = FakeTCPStore
    # Mirror real PyTorch where `from .rendezvous import rendezvous` shadows the submodule attribute.
    dist_mod.rendezvous = lambda *a, **kw: None
    rdzv_child_mod = types.ModuleType("torch.distributed.rendezvous")
    rdzv_child_mod.TCPStore = FakeTCPStore
    elastic_mod = types.ModuleType("torch.distributed.elastic")
    rdzv_mod = types.ModuleType("torch.distributed.elastic.rendezvous")
    c10d_mod = types.ModuleType("torch.distributed.elastic.rendezvous.c10d_rendezvous_backend")
    c10d_mod.TCPStore = FakeTCPStore
    static_mod = types.ModuleType("torch.distributed.elastic.rendezvous.static_tcp_rendezvous")
    static_mod.TCPStore = FakeTCPStore
    run_mod = types.ModuleType("torch.distributed.run")
    called = {}

    user_dir = tmp_path / "code"
    user_dir.mkdir()
    marker = tmp_path / "ran.txt"
    target_script = user_dir / "train.py"
    target_script.write_text(
        "import sys, torch.distributed as d\n"
        "r = sys.modules['torch.distributed.rendezvous']\n"
        "s = r.TCPStore('10.0.0.1', 29500, 2, False, 30)\n"
        "assert isinstance(s, d.TCPStore) and s.use_libuv is False\n"
        f"open({str(marker)!r}, 'w').write(' '.join(sys.argv))\n",
        encoding="utf-8",
    )

    def fake_main():
        store = c10d_mod.TCPStore("10.0.0.1", 29500)
        assert isinstance(store, dist_mod.TCPStore)
        assert store.use_libuv is False
        assert os.environ.get("USE_LIBUV") == "0"
        called["argv"] = list(sys.argv)
        boot_path = Path(sys.argv[2])
        assert boot_path.is_file()
        called["boot_path"] = boot_path
        # Execute the worker bootstrap exactly as torchrun launches child processes
        saved_argv = list(sys.argv)
        saved_path0 = sys.path[0]
        try:
            sys.argv = [str(boot_path), *sys.argv[3:]]
            runpy.run_path(str(boot_path), run_name="__main__")
        finally:
            sys.argv = saved_argv
            sys.path[0] = saved_path0

    run_mod.main = fake_main

    for name, mod in (
        ("torch", torch_mod),
        ("torch.distributed", dist_mod),
        ("torch.distributed.rendezvous", rdzv_child_mod),
        ("torch.distributed.elastic", elastic_mod),
        ("torch.distributed.elastic.rendezvous", rdzv_mod),
        ("torch.distributed.elastic.rendezvous.c10d_rendezvous_backend", c10d_mod),
        ("torch.distributed.elastic.rendezvous.static_tcp_rendezvous", static_mod),
        ("torch.distributed.run", run_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("XGPU_WORK_ROOT", str(tmp_path))
    monkeypatch.delenv("USE_LIBUV", raising=False)
    monkeypatch.setattr(sys, "argv", ["-c", "--nnodes=2", str(target_script), "--lr", "3e-4"])

    exec(compile(TORCHRUN_COMPAT_SNIPPET, "<test-torchrun>", "exec"), {})
    assert called["argv"][:2] == ["torchrun", "--nnodes=2"]
    assert called["argv"][3:] == [str(target_script), "--lr", "3e-4"]
    assert marker.read_text() == f"{target_script} --lr 3e-4"
    assert not called["boot_path"].exists()  # cleaned up in finally


def test_worker_bootstrap_binds_windows_gloo_to_ipv4_bind_address(monkeypatch, tmp_path):
    import runpy
    import sys
    import types

    from xgpu.workloads.script_runner import _WORKER_BOOTSTRAP

    class FakeOptions:
        def __init__(self):
            self._devices = []
            self._threads = 0
            self._timeout = None

    class FakeGloo:
        _Options = FakeOptions
        created_hosts = []
        init_calls = []

        @staticmethod
        def create_device(hostname="", interface=""):
            FakeGloo.created_hosts.append((hostname, interface))
            return f"dev:{hostname}"

        def __init__(self, store, rank, size, opts):
            FakeGloo.init_calls.append((rank, size, opts._devices, opts._timeout))

    c10d_mod = types.ModuleType("torch.distributed.distributed_c10d")
    c10d_mod.ProcessGroupGloo = FakeGloo
    monkeypatch.setitem(sys.modules, "torch.distributed.distributed_c10d", c10d_mod)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("XGPU_BIND_ADDRESS", "192.168.18.227")
    monkeypatch.delenv("USE_LIBUV", raising=False)

    boot = tmp_path / "boot.py"
    boot.write_text(_WORKER_BOOTSTRAP, encoding="utf-8")
    target = tmp_path / "train.py"
    target.write_text(
        "import sys\n"
        "c10d = sys.modules['torch.distributed.distributed_c10d']\n"
        "pg = c10d.ProcessGroupGloo('store', 0, 2, timeout=30)\n"
        "assert isinstance(pg, c10d.ProcessGroupGloo)\n"
        "assert c10d.ProcessGroupGloo._Options is not None\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", [str(boot), str(target)])
    runpy.run_path(str(boot), run_name="__main__")

    assert FakeGloo.created_hosts == [("192.168.18.227", "")]
    assert FakeGloo.init_calls == [(0, 2, ["dev:192.168.18.227"], 30)]


def test_blender_synthetic_compresses_inline_script_under_windows_32kb_limit():
    params = BlenderSyntheticParams(model_id=1, images=10, images_per_task=10, device="AUTO")
    cmd = BlenderSynthetic().build_command(params, 0, 9)
    expr = cmd[cmd.index("--python-expr") + 1]
    assert len(expr) < 12_000  # well below Windows CreateProcessW 32,767 char ceiling
    ast.parse(expr)


def test_video_encode_pads_odd_dimensions_safely_for_yuv420p():
    params = VideoEncodeParams(render_id=1, codec=VideoCodec.H264, device=EncodeDevice.CPU, quality=20)
    cmd = VideoEncode().build_command(params, "exr")
    assert "-vf" in cmd
    assert cmd[cmd.index("-vf") + 1] == "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    assert "-apply_trc" in cmd
