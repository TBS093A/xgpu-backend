"""Command-line interface (`xgpu`) built cleanly on top of XgpuClient."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from .client import XgpuClient, XgpuError
from .config import normalize_api_base, save_config
from .formatters import (
    format_arena_markdown,
    format_job_markdown,
    format_optimize_markdown,
    format_status_text,
)


def _emit(data: Any, *, as_json: bool = False, text: str | None = None) -> None:
    if as_json or text is None:
        print(json.dumps(data, indent=2, sort_keys=False))
    else:
        print(text)


def _make_client(args: argparse.Namespace) -> XgpuClient:
    return XgpuClient(
        base_url=getattr(args, "url", None),
        token=getattr(args, "token", None),
        config_path=getattr(args, "config", None),
    )


def _resolve_login_base(url: str, token: str) -> tuple[str, dict[str, Any]]:
    base = normalize_api_base(url)
    candidates = [base]
    if not base.endswith("/api"):
        candidates.append(f"{base}/api")
    last_err: Exception | None = None
    for candidate in candidates:
        client = XgpuClient(base_url=candidate, token=token, timeout=15.0)
        try:
            return candidate, client.me()
        except XgpuError as exc:
            if exc.status_code == 403:
                try:
                    client.list_nodes(limit=1)
                    return candidate, {"username": "scoped-token"}
                except XgpuError as inner_exc:
                    last_err = inner_exc
                    continue
            last_err = exc
    raise last_err or XgpuError("Login verification failed")


def _cmd_login(args: argparse.Namespace) -> int:
    if not args.url:
        raise ValueError("Provide --url, e.g. `xgpu login --url https://xgpu.00x097.com --token ...`.")
    token = args.token or (os.environ.get(args.token_env, "") if args.token_env else "")
    if not token:
        raise ValueError("Provide --token or --token-env pointing to a non-empty Personal Access Token.")
    resolved_url, me = _resolve_login_base(args.url, token)
    path = save_config(resolved_url, token, path=args.config)
    _emit(
        {"saved_to": str(path), "base_url": resolved_url, "user": me},
        as_json=args.json,
        text=f"Logged in as {me.get('username') or me.get('email')} ({resolved_url}) -> saved to {path}",
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    client = _make_client(args)
    try:
        me = client.me()
    except XgpuError as exc:
        if exc.status_code != 403:
            raise
        me = {"username": "scoped-token"}
    nodes = (client.list_nodes() or {}).get("items") or []
    endpoints = (client.list_endpoints() or {}).get("items") or []
    try:
        storage = client.storage_stats()
    except XgpuError:
        storage = None
    payload = {"user": me, "nodes": nodes, "endpoints": endpoints, "storage": storage}
    _emit(payload, as_json=args.json, text=format_status_text(me, nodes, endpoints, storage))
    return 0


def _cmd_nodes(args: argparse.Namespace) -> int:
    data = _make_client(args).list_nodes()
    items = data.get("items") or []
    lines = [f"{n.get('id')}\t{n.get('name')}\t{n.get('status')}\t{','.join(n.get('capabilities') or [])}" for n in items]
    _emit(data, as_json=args.json, text="\n".join(lines) or "No GPU nodes found.")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    data = _make_client(args).list_models()
    items = data.get("items") or []
    lines = [f"{m.get('id')}\t{m.get('architecture') or '-'}\t{m.get('task') or '-'}\t{m.get('name')}" for m in items]
    _emit(data, as_json=args.json, text="\n".join(lines) or "No AI models found.")
    return 0


def _cmd_pull_hf(args: argparse.Namespace) -> int:
    res = _make_client(args).pull_hf(
        args.repo_id,
        name=args.name,
        revision=args.revision,
        filename=args.file,
        architecture=args.architecture,
        task=args.task,
    )
    _emit(res, as_json=args.json, text=f"Pulled {args.repo_id} -> model #{res.get('id', res.get('model_id', '?'))}")
    return 0


def _cmd_submit(args: argparse.Namespace) -> int:
    params = json.loads(args.params) if args.params else {}
    client = _make_client(args)
    job = client.submit_job(args.workload_type, params, project_id=args.project_id, pool_id=args.pool_id)
    if args.watch and job.get("id"):
        def _on_update(cur: dict[str, Any], new_lines: list[str]) -> None:
            for line in new_lines:
                print(line, file=sys.stderr)
        job = client.wait_job(str(job["id"]), poll_interval=args.poll_interval, on_update=_on_update)
    text = format_job_markdown(job) if args.markdown else f"Job {job.get('id')} -> {job.get('status')}"
    _emit(job, as_json=args.json, text=text)
    return 0 if str(job.get("status", "")).upper() != "FAILED" else 2


def _cmd_logs(args: argparse.Namespace) -> int:
    client = _make_client(args)
    if args.follow:
        def _on_update(_cur: dict[str, Any], new_lines: list[str]) -> None:
            for line in new_lines:
                print(line)
        job = client.wait_job(args.job_id, poll_interval=args.poll_interval, on_update=_on_update)
        return 0 if str(job.get("status", "")).upper() != "FAILED" else 2
    lines = client.get_job_logs(args.job_id)
    _emit({"job_id": args.job_id, "lines": lines}, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    client = _make_client(args)
    plan = client.optimize_plan(
        args.ai_model_id,
        pool_id=args.pool_id,
        target_context_length=args.context,
        prefer_throughput=not args.prefer_memory,
    )
    deployed = None
    if args.deploy:
        ep_name = args.name or f"opt-model-{args.ai_model_id}"
        deployed = client.create_endpoint(
            {"name": ep_name, "params": {"ai_model_id": args.ai_model_id, **(plan.get("recommended_params") or {})}}
        )
    out = {"plan": plan, "endpoint": deployed} if deployed is not None else plan
    text = format_optimize_markdown(plan)
    if deployed is not None:
        text += f"\n\nDeployed endpoint #{deployed.get('id')} (`{deployed.get('name')}`)."
    _emit(out, as_json=args.json, text=text)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    client = _make_client(args)
    if args.serve_action == "list":
        data = client.list_endpoints()
        items = data.get("items") or []
        lines = [f"{e.get('id')}\t{e.get('name')}\t{e.get('status')}\t{e.get('ready_replicas', 0)}/{e.get('max_replicas', 1)}" for e in items]
        _emit(data, as_json=args.json, text="\n".join(lines) or "No endpoints found.")
        return 0
    if args.serve_action == "delete":
        res = client.delete_endpoint(args.endpoint_id)
        _emit(res or {"deleted": args.endpoint_id}, as_json=args.json, text=f"Deleted endpoint #{args.endpoint_id}")
        return 0
    if args.serve_action == "chat":
        res = client.chat_completions(
            args.model,
            [{"role": "user", "content": args.prompt}],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        content = (((res.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        _emit(res, as_json=args.json, text=content)
        return 0
    raise ValueError(f"Unknown serve subcommand: {args.serve_action}")


def _cmd_eval_arena(args: argparse.Namespace) -> int:
    endpoint_ids = [int(x.strip()) for x in args.endpoints.split(",") if x.strip()]
    prompts = json.loads(args.prompts_json) if args.prompts_json else (args.prompt or [])
    res = _make_client(args).run_eval_arena(
        name=args.name,
        endpoint_ids=endpoint_ids,
        prompts=prompts or None,
        dataset_id=args.dataset_id,
        judge_endpoint_id=args.judge,
        rubric=args.rubric,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    _emit(res, as_json=args.json, text=format_arena_markdown(res))
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    client = _make_client(args)
    if args.mcp_action == "list":
        data = client.list_mcp_tools()
        tools = data.get("tools") or []
        lines = [f"{t.get('name')}\t{(t.get('description') or '')[:80]}" for t in tools]
        _emit(data, as_json=args.json, text="\n".join(lines) or "No MCP tools available.")
        return 0
    if args.mcp_action == "call":
        tool_args = json.loads(args.args) if args.args else {}
        res = client.call_mcp(args.tool_name, tool_args)
        _emit(res, as_json=args.json)
        return 0
    raise ValueError(f"Unknown mcp subcommand: {args.mcp_action}")


def _cmd_plugins(args: argparse.Namespace) -> int:
    data = _make_client(args).list_plugins()
    items = data.get("plugins") or data.get("items") or []
    lines = [f"{p.get('slug') or p.get('id')}\t{p.get('version') or '-'}\t{p.get('status') or '-'}" for p in items]
    _emit(data, as_json=args.json, text="\n".join(lines) or "No plugins registered.")
    return 0


def _common_flags() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default=argparse.SUPPRESS, help="XGPU API base URL")
    common.add_argument("--token", default=argparse.SUPPRESS, help="XGPU Personal Access Token")
    common.add_argument("--config", default=argparse.SUPPRESS, help="Path to config JSON")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit raw JSON output")
    common.add_argument("--markdown", action="store_true", default=argparse.SUPPRESS, help="Emit Markdown summary output")
    return common


def _add_serve_parser(sub: Any, parents: list[argparse.ArgumentParser]) -> None:
    p_serve = sub.add_parser("serve", help="Manage and query serving endpoints", parents=parents)
    serve_sub = p_serve.add_subparsers(dest="serve_action", required=True)
    serve_sub.add_parser("list", help="List endpoints", parents=parents).set_defaults(func=_cmd_serve)
    p_del = serve_sub.add_parser("delete", help="Delete an endpoint", parents=parents)
    p_del.add_argument("endpoint_id", type=int)
    p_del.set_defaults(func=_cmd_serve)
    p_chat = serve_sub.add_parser("chat", help="Send a prompt via OpenAI /v1/chat/completions", parents=parents)
    p_chat.add_argument("model", help="Endpoint name or ID")
    p_chat.add_argument("prompt", help="User message prompt")
    p_chat.add_argument("--temperature", type=float, default=0.2)
    p_chat.add_argument("--max-tokens", type=int, default=512)
    p_chat.set_defaults(func=_cmd_serve)


def _add_mcp_parser(sub: Any, parents: list[argparse.ArgumentParser]) -> None:
    p_mcp = sub.add_parser("mcp", help="List or call Unified Core + Plugin MCP tools", parents=parents)
    mcp_sub = p_mcp.add_subparsers(dest="mcp_action", required=True)
    mcp_sub.add_parser("list", help="List available MCP tools", parents=parents).set_defaults(func=_cmd_mcp)
    p_call = mcp_sub.add_parser("call", help="Invoke an MCP tool", parents=parents)
    p_call.add_argument("tool_name", help="Tool name, e.g. endpoints.optimize_plan")
    p_call.add_argument("--args", default="{}", help="JSON arguments object")
    p_call.set_defaults(func=_cmd_mcp)


def _add_workload_parsers(sub: Any, parents: list[argparse.ArgumentParser]) -> None:
    p_hf = sub.add_parser("pull-hf", help="Pull an AI model from Hugging Face into XGPU", parents=parents)
    p_hf.add_argument("repo_id", help="Hugging Face repo ID (e.g. Qwen/Qwen2.5-1.5B-Instruct-GGUF)")
    p_hf.add_argument("--name", help="Display name in XGPU catalog")
    p_hf.add_argument("--revision", help="Git branch/tag/commit")
    p_hf.add_argument("--file", help="Specific GGUF or weight file inside the repo")
    p_hf.add_argument("--architecture", help="Model architecture (LLM, VLM, DIFFUSION, EMBEDDING, ...)")
    p_hf.add_argument("--task", help="Task category (text-generation, text-to-image, ...)")
    p_hf.set_defaults(func=_cmd_pull_hf)

    p_sub = sub.add_parser("submit", help="Submit a GPU workload job", parents=parents)
    p_sub.add_argument("workload_type", help="Workload type (blender-render, image-generation, lora-finetune, ...)")
    p_sub.add_argument("--params", default="{}", help="JSON object of workload parameters")
    p_sub.add_argument("--project-id", type=int)
    p_sub.add_argument("--pool-id", type=int)
    p_sub.add_argument("--watch", action="store_true", help="Wait for job completion and stream logs")
    p_sub.add_argument("--poll-interval", type=float, default=2.0)
    p_sub.set_defaults(func=_cmd_submit)

    p_logs = sub.add_parser("logs", help="View or follow job logs", parents=parents)
    p_logs.add_argument("job_id")
    p_logs.add_argument("-f", "--follow", action="store_true")
    p_logs.add_argument("--poll-interval", type=float, default=2.0)
    p_logs.set_defaults(func=_cmd_logs)

    p_opt = sub.add_parser("optimize", help="Run Auto-Optimizer GPU Profiler for a model", parents=parents)
    p_opt.add_argument("ai_model_id", type=int)
    p_opt.add_argument("--pool-id", type=int)
    p_opt.add_argument("--context", type=int, default=4096)
    p_opt.add_argument("--prefer-memory", action="store_true")
    p_opt.add_argument("--deploy", action="store_true", help="Create the recommended endpoint immediately")
    p_opt.add_argument("--name", help="Endpoint name when --deploy is set")
    p_opt.set_defaults(func=_cmd_optimize)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xgpu", description="XGPU GPU compute, serving & AI CLI")
    parser.add_argument("--url", default=None, help="XGPU API base URL (overrides XGPU_URL and config)")
    parser.add_argument("--token", default=None, help="XGPU Personal Access Token (overrides XGPU_TOKEN and config)")
    parser.add_argument("--config", default=None, help="Path to config JSON (default ~/.config/xgpu/config.json)")
    parser.add_argument("--json", action="store_true", default=False, help="Emit raw JSON output")
    parser.add_argument("--markdown", action="store_true", default=False, help="Emit Markdown summary output where supported")

    parents = [_common_flags()]
    sub = parser.add_subparsers(dest="command", required=True)

    p_login = sub.add_parser("login", help="Verify and save XGPU API URL + PAT", parents=parents)
    p_login.add_argument("--token-env", help="Read token from this environment variable")
    p_login.set_defaults(func=_cmd_login)

    sub.add_parser("status", help="Show account, GPU nodes, serving & storage status", parents=parents).set_defaults(func=_cmd_status)
    sub.add_parser("nodes", help="List GPU worker nodes", parents=parents).set_defaults(func=_cmd_nodes)
    sub.add_parser("models", help="List AI models", parents=parents).set_defaults(func=_cmd_models)
    sub.add_parser("plugins", help="List installed XGPU plugins", parents=parents).set_defaults(func=_cmd_plugins)

    _add_workload_parsers(sub, parents)
    _add_serve_parser(sub, parents)

    p_arena = sub.add_parser("eval-arena", help="Run Model Evaluation Arena (LLM-as-a-Judge)", parents=parents)
    p_arena.add_argument("--name", default="CLI Eval Arena")
    p_arena.add_argument("--endpoints", required=True, help="Comma-separated endpoint IDs (2-6)")
    p_arena.add_argument("--prompt", action="append", help="Evaluation prompt (repeatable)")
    p_arena.add_argument("--prompts-json", help="JSON list of evaluation prompts")
    p_arena.add_argument("--dataset-id", type=int)
    p_arena.add_argument("--judge", type=int, help="Judge endpoint ID")
    p_arena.add_argument("--rubric", default="general")
    p_arena.add_argument("--max-tokens", type=int, default=256)
    p_arena.add_argument("--temperature", type=float, default=0.2)
    p_arena.set_defaults(func=_cmd_eval_arena)

    _add_mcp_parser(sub, parents)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (XgpuError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
