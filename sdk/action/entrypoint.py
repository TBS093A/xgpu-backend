"""Zero-dependency entrypoint for the reusable XGPU GitHub Action (`sdk/action/action.yml`)."""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from xgpu_sdk import XgpuClient, XgpuError
from xgpu_sdk.formatters import (
    format_arena_markdown,
    format_job_markdown,
    format_optimize_markdown,
)


def _write_github_output(name: str, value: str, env: dict[str, str]) -> None:
    out_path = env.get("GITHUB_OUTPUT")
    if not out_path:
        return
    delimiter = f"EOF_{uuid.uuid4().hex}"
    with Path(out_path).open("a", encoding="utf-8") as fh:
        fh.write(f"{name}<<{delimiter}\n{value}\n{delimiter}\n")


def _append_step_summary(markdown: str, env: dict[str, str]) -> None:
    summary_path = env.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    with Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write(markdown + "\n\n")


def _run_submit(client: XgpuClient, env: dict[str, str]) -> tuple[dict[str, Any], str, int]:
    workload = env.get("INPUT_WORKLOAD_TYPE", "").strip()
    if not workload:
        raise ValueError("INPUT_WORKLOAD_TYPE is required for mode=submit")
    params = json.loads(env.get("INPUT_PARAMS_JSON") or "{}")
    job = client.submit_job(workload, params)
    if env.get("INPUT_WATCH", "true").lower() == "true" and job.get("id"):
        job = client.wait_job(str(job["id"]), on_update=lambda _c, lines: [print(x) for x in lines])
    md = format_job_markdown(job)
    rc = 1 if str(job.get("status", "")).upper() == "FAILED" else 0
    return job, md, rc


def _run_arena(client: XgpuClient, env: dict[str, str]) -> tuple[dict[str, Any], str, int]:
    ep_raw = env.get("INPUT_ENDPOINTS", "")
    endpoint_ids = [int(x.strip()) for x in ep_raw.split(",") if x.strip()]
    if len(endpoint_ids) < 2:
        raise ValueError("INPUT_ENDPOINTS must contain at least 2 comma-separated endpoint IDs")
    prompts = json.loads(env.get("INPUT_PROMPTS_JSON") or "[]")
    dataset_raw = env.get("INPUT_DATASET_ID", "").strip()
    judge_raw = env.get("INPUT_JUDGE_ENDPOINT_ID", "").strip()
    res = client.run_eval_arena(
        name=env.get("INPUT_ARENA_NAME") or "CI Eval Arena",
        endpoint_ids=endpoint_ids,
        prompts=prompts or None,
        dataset_id=int(dataset_raw) if dataset_raw else None,
        judge_endpoint_id=int(judge_raw) if judge_raw else None,
        rubric=env.get("INPUT_RUBRIC") or "general",
    )
    return res, format_arena_markdown(res), 0


def _run_optimize(client: XgpuClient, env: dict[str, str]) -> tuple[dict[str, Any], str, int]:
    raw_id = env.get("INPUT_AI_MODEL_ID", "").strip()
    if not raw_id:
        raise ValueError("INPUT_AI_MODEL_ID is required for mode=optimize-plan")
    plan = client.optimize_plan(int(raw_id))
    return plan, format_optimize_markdown(plan), 0


def _run_mcp(client: XgpuClient, env: dict[str, str]) -> tuple[dict[str, Any], str, int]:
    tool = env.get("INPUT_MCP_TOOL", "").strip()
    if not tool:
        raise ValueError("INPUT_MCP_TOOL is required for mode=mcp")
    args = json.loads(env.get("INPUT_MCP_ARGS_JSON") or "{}")
    res = client.call_mcp(tool, args)
    md = f"### XGPU MCP `{tool}`\n\n```json\n{json.dumps(res, indent=2)}\n```"
    return res, md, 0


def run_action(env: dict[str, str] | None = None) -> int:
    effective = dict(os.environ if env is None else env)
    client = XgpuClient(base_url=effective.get("XGPU_URL"), token=effective.get("XGPU_TOKEN"))
    mode = (effective.get("INPUT_MODE") or "submit").strip().lower()
    handlers = {
        "submit": _run_submit,
        "eval-arena": _run_arena,
        "optimize-plan": _run_optimize,
        "mcp": _run_mcp,
    }
    handler = handlers.get(mode)
    if handler is None:
        raise ValueError(f"Unsupported mode: {mode!r} (expected one of {sorted(handlers)})")

    result, markdown, rc = handler(client, effective)
    _write_github_output("result_json", json.dumps(result), effective)
    _write_github_output("summary_markdown", markdown, effective)
    _append_step_summary(markdown, effective)
    print(markdown)
    return rc


def main() -> int:
    try:
        return run_action()
    except (XgpuError, ValueError, json.JSONDecodeError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
