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


def _encode_script_body(script: str) -> str:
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


def inline_python_command(script: str, args: dict) -> list[str]:
    """``python -c`` with ``ARGS`` defined in front of ``script`` (paths rebased for native agents)."""
    return ["python", "-c", f"{args_binding(args)}{_encode_script_body(script)}"]


def torchrun_inline_command(
    script: str,
    args: dict,
    *,
    nproc_per_node: int,
    nnodes: int = 1,
    rdzv_endpoint: str | None = None,
    rdzv_id: str | None = None,
) -> list[str]:
    """Run an inline script across local or multi-node GPUs via ``torch.distributed.run``.

    Writes the script to a unique file inside the attempt's own ``XGPU_WORK_ROOT`` (avoiding
    cross-attempt filename collisions on shared native hosts) and invokes ``sys.executable -m
    torch.distributed.run`` so managed ``uv`` venvs work without ``torchrun`` on ``PATH``.
    """
    payload = f"{args_binding(args)}{_encode_script_body(script)}"
    if nnodes > 1 and rdzv_endpoint:
        dist_flags = [
            f"--nnodes={int(nnodes)}",
            f"--nproc_per_node={int(nproc_per_node)}",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint={rdzv_endpoint}",
            f"--rdzv-id={rdzv_id or 'xgpu-gang'}",
        ]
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
        "        sys.executable, '-m', 'torch.distributed.run',\n"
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
