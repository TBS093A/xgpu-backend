"""Shared inline Python script builder for containerized and native (Windows/Linux) workloads.

Single source of truth for:
- rebasing container ``/work/...`` paths inside embedded JSON ``ARGS`` onto ``XGPU_WORK_ROOT``
  when running on a native agent (shared by ``AiModelWorkload`` and ``BlenderSynthetic``);
- launching inline multi-GPU scripts via ``sys.executable -m torch.distributed.run`` using a
  unique temporary script inside the attempt's own work directory (never a shared ``/tmp`` name).
"""

from __future__ import annotations

import ast
import base64
import json
import zlib
from collections.abc import Sequence

from xgpu.workloads.base import WORK_ROOT

# Windows CreateProcessW rejects command lines longer than 32,767 characters (os error 87)
# after argv quoting/escaping. Compressing larger inline scripts keeps every workload well
# below that ceiling without altering the agent protocol.
INLINE_COMPRESS_THRESHOLD = 12_000

ARGS_PREAMBLE = f"""import json, os
def _xgpu_rebase(value, root=os.environ.get("XGPU_WORK_ROOT") or {WORK_ROOT!r}):
    if isinstance(value, dict):
        return {{key: _xgpu_rebase(item, root) for key, item in value.items()}}
    if isinstance(value, list):
        return [_xgpu_rebase(item, root) for item in value]
    if not isinstance(value, str) or root == {WORK_ROOT!r}:
        return value
    if value == {WORK_ROOT!r}:
        return root
    if value.startswith({WORK_ROOT + "/"!r}):
        return os.path.join(root, *value[{len(WORK_ROOT) + 1}:].split("/"))
    return value
"""


def args_binding(args: dict) -> str:
    """Python snippet defining ``ARGS`` with container paths rebased onto ``XGPU_WORK_ROOT``."""
    return f"{ARGS_PREAMBLE}ARGS = _xgpu_rebase(json.loads({json.dumps(args)!r}))\n"


def encode_script_body(script: str) -> str:
    """Keep short scripts verbatim; zlib+base64 larger scripts to stay under Windows' 32 KB limit."""
    if len(script) <= INLINE_COMPRESS_THRESHOLD:
        return script
    blob = base64.b64encode(zlib.compress(script.encode("utf-8"), level=9)).decode("ascii")
    return (
        "import base64, zlib\n"
        "exec(compile("
        f"zlib.decompress(base64.b64decode({blob!r})).decode('utf-8'), "
        "'<xgpu-workload>', 'exec'))\n"
    )


# Universal torchrun wrapper: PyTorch 2.4/2.5's c10d_rendezvous_backend._create_tcp_store()
# AND child-worker rendezvous._create_c10d_store() (TORCHELASTIC_USE_AGENT_STORE=True branch)
# call TCPStore(...) without forwarding USE_LIBUV=0, which crashes on PyTorch builds compiled
# without libuv (notably official Windows wheels). Wrapping TCPStore in the parent launcher AND
# executing child ranks through a tiny runpy bootstrap guarantees torch.distributed.rendezvous
# uses use_libuv=False across every Python distribution (including uv/standalone venvs) while
# staying a no-op on Linux platforms with native libuv support.
_WORKER_BOOTSTRAP = """import importlib, os, runpy, sys
if os.environ.get("USE_LIBUV") == "0":
    import torch.distributed as _d
    # torch.distributed.__init__ shadows the submodule with the function `rendezvous`, so look up
    # the real module via importlib / sys.modules instead of `import torch.distributed.rendezvous as _r`.
    _r = sys.modules.get("torch.distributed.rendezvous") or importlib.import_module("torch.distributed.rendezvous")
    _orig = _d.TCPStore
    def _compat(*a, **kw):
        kw.setdefault("use_libuv", False)
        return _orig(*a, **kw)
    _r.TCPStore = _compat
# On Windows, Gloo's libuv lookupAddrForIface() picks the first interface address (typically an
# unroutable IPv6 link-local fe80:: without zone scope ID), hanging connectFullMesh indefinitely.
# Binding ProcessGroupGloo directly via create_device(hostname=XGPU_BIND_ADDRESS) forces IPv4 on
# the backend-selected shared fabric while leaving Linux NCCL/Gloo untouched.
_bind_ip = os.environ.get("XGPU_BIND_ADDRESS")
if sys.platform == "win32" and _bind_ip:
    _c10d = sys.modules.get("torch.distributed.distributed_c10d") or importlib.import_module("torch.distributed.distributed_c10d")
    _orig_gloo = getattr(_c10d, "ProcessGroupGloo", None)
    if _orig_gloo is not None and hasattr(_orig_gloo, "_Options") and hasattr(_orig_gloo, "create_device"):
        class _GlooMeta(type):
            def __instancecheck__(cls, inst):
                return isinstance(inst, _orig_gloo)
            def __getattr__(cls, name):
                return getattr(_orig_gloo, name)
        class _GlooIPv4(metaclass=_GlooMeta):
            def __new__(cls, store, rank, size, timeout=None, *a, **kw):
                if isinstance(timeout, _orig_gloo._Options):
                    return _orig_gloo(store, rank, size, timeout)
                _opts = _orig_gloo._Options()
                _opts._devices = [_orig_gloo.create_device(hostname=_bind_ip)]
                _opts._threads = 2
                if timeout is not None:
                    _opts._timeout = timeout
                return _orig_gloo(store, rank, size, _opts)
        _c10d.ProcessGroupGloo = _GlooIPv4
_target = sys.argv[1]
sys.argv = [_target, *sys.argv[2:]]
sys.path[0] = os.path.dirname(os.path.abspath(_target))
runpy.run_path(_target, run_name="__main__")
"""

TORCHRUN_COMPAT_SNIPPET = f"""import os, sys, tempfile, torch.distributed as _dist
_orig_store = _dist.TCPStore
def _xgpu_tcp_store(*a, **kw):
    if os.environ.get("USE_LIBUV") == "0":
        kw.setdefault("use_libuv", False)
    try:
        return _orig_store(*a, **kw)
    except RuntimeError as _exc:
        if "use_libuv" in str(_exc) and kw.get("use_libuv", True) is not False:
            os.environ["USE_LIBUV"] = "0"
            kw["use_libuv"] = False
            return _orig_store(*a, **kw)
        raise
# Keep _dist.TCPStore as the real class so dynamic_rendezvous's isinstance(store, dist.TCPStore) succeeds.
import torch.distributed.elastic.rendezvous.c10d_rendezvous_backend as _c10d_rdzv
_c10d_rdzv.TCPStore = _xgpu_tcp_store
try:
    import torch.distributed.elastic.rendezvous.static_tcp_rendezvous as _static_rdzv
    _static_rdzv.TCPStore = _xgpu_tcp_store
except Exception:
    pass
_root = os.environ.get("XGPU_WORK_ROOT") or tempfile.gettempdir()
os.makedirs(_root, exist_ok=True)
_fd, _boot = tempfile.mkstemp(prefix=".xgpu_worker_", suffix=".py", dir=_root)
try:
    with os.fdopen(_fd, "w", encoding="utf-8") as _f:
        _f.write({_WORKER_BOOTSTRAP!r})
    _args = list(sys.argv[1:])
    _idx = next((_i for _i, _a in enumerate(_args) if not _a.startswith("-")), None)
    if _idx is not None:
        _args.insert(_idx, _boot)
    from torch.distributed.run import main as _torchrun_main
    sys.argv = ["torchrun", *_args]
    _torchrun_main()
finally:
    try:
        os.remove(_boot)
    except OSError:
        pass
"""


def torchrun_command(args: Sequence[str]) -> list[str]:
    """Launch ``torch.distributed.run`` with automatic ``TCPStore(use_libuv=False)`` fallback."""
    return ["python", "-c", TORCHRUN_COMPAT_SNIPPET, *args]


def inline_python_command(script: str, args: dict) -> list[str]:
    """``python -c`` with ``ARGS`` defined in front of ``script`` (paths rebased for native agents)."""
    return ["python", "-c", f"{args_binding(args)}{encode_script_body(script)}"]


def torchrun_inline_command(
    script: str,
    args: dict,
    *,
    nproc_per_node: int,
    nnodes: int = 1,
    rdzv_endpoint: str | None = None,
    rdzv_id: str | None = None,
    is_host: bool | None = None,
) -> list[str]:
    """Run an inline script across local or multi-node GPUs via ``torch.distributed.run``.

    Writes the script to a unique file inside the attempt's own ``XGPU_WORK_ROOT`` (avoiding
    cross-attempt filename collisions on shared native hosts) and invokes ``sys.executable -c
    TORCHRUN_COMPAT_SNIPPET`` so managed ``uv`` venvs work without ``torchrun`` on ``PATH`` and
    non-libuv PyTorch builds (e.g. Windows) automatically fall back cleanly.
    """
    payload = f"{args_binding(args)}{encode_script_body(script)}"
    if nnodes > 1 and rdzv_endpoint:
        dist_flags = [
            f"--nnodes={int(nnodes)}",
            f"--nproc_per_node={int(nproc_per_node)}",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint={rdzv_endpoint}",
            f"--rdzv-id={rdzv_id or 'xgpu-gang'}",
        ]
        if is_host is not None:
            dist_flags.append(f"--rdzv-conf=is_host={'true' if is_host else 'false'}")
    else:
        dist_flags = ["--standalone", f"--nproc_per_node={int(nproc_per_node)}"]
    launcher = (
        "import os, subprocess, sys, tempfile\n"
        f"root = os.environ.get('XGPU_WORK_ROOT') or {WORK_ROOT!r}\n"
        "os.makedirs(root, exist_ok=True)\n"
        "fd, path = tempfile.mkstemp(prefix='.xgpu_entry_', suffix='.py', dir=root)\n"
        "try:\n"
        "    with os.fdopen(fd, 'w', encoding='utf-8') as handle:\n"
        f"        handle.write({payload!r})\n"
        "    rc = subprocess.call([\n"
        f"        sys.executable, '-c', {TORCHRUN_COMPAT_SNIPPET!r},\n"
        f"        *{dist_flags!r}, path,\n"
        "    ])\n"
        "finally:\n"
        "    try:\n"
        "        os.remove(path)\n"
        "    except OSError:\n"
        "        pass\n"
        "sys.exit(rc)\n"
    )
    return ["python", "-c", launcher]


def extract_command_args(command: list[str]) -> dict:
    """Inverse of ``inline_python_command`` (and ``torchrun_inline_command``), for tests/diagnostics."""
    source = command[2]
    for line in source.splitlines():
        if line.startswith("ARGS = "):
            literal = line.split("json.loads(", 1)[1][: -len("))")]
            return json.loads(ast.literal_eval(literal))
        if "handle.write(" in line:
            inner = ast.literal_eval(line.split("handle.write(", 1)[1].rstrip(")"))
            return extract_command_args(["python", "-c", inner])
    raise ValueError("No embedded ARGS found in command")
