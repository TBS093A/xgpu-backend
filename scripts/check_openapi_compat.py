#!/usr/bin/env python3
"""OpenAPI 3.1 backwards-compatibility checker for FastAPI specs.

Detects breaking API changes between a base OpenAPI 3.1 JSON document and a candidate head spec:
  - Removed path or HTTP operation
  - Added required query/path/header parameter or removed existing parameter
  - Added required property in a JSON request body schema
  - Removed 2xx response status code or removed property from a 2xx JSON response schema
  - Removed enum value from a request schema

Usage:
  python3 scripts/check_openapi_compat.py <base_openapi.json> <head_openapi.json>
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

_HTTP_METHODS = ("get", "post", "put", "patch", "delete", "head", "options")


def _resolve_ref(spec: dict[str, Any], schema: Any, seen: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {}
    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return schema
    seen = seen or set()
    if ref in seen:
        return {}
    seen.add(ref)
    node: Any = spec
    for part in ref[2:].split("/"):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return {}
    return _resolve_ref(spec, node, seen)


def _json_schema(spec: dict[str, Any], container: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(container, dict):
        return {}
    content = container.get("content") or {}
    media = content.get("application/json")
    if not isinstance(media, dict):
        return {}
    return _resolve_ref(spec, media.get("schema") or {})


def _check_parameters(op_key: str, base_op: dict[str, Any], head_op: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    base_params = {(p.get("in"), p.get("name")): p for p in (base_op.get("parameters") or []) if isinstance(p, dict)}
    head_params = {(p.get("in"), p.get("name")): p for p in (head_op.get("parameters") or []) if isinstance(p, dict)}
    for key, bparam in base_params.items():
        if key not in head_params:
            issues.append(f"{op_key}: removed parameter {key[0]}:{key[1]}")
        elif not bparam.get("required") and head_params[key].get("required"):
            issues.append(f"{op_key}: optional parameter {key[0]}:{key[1]} became required")
    for key, hparam in head_params.items():
        if key not in base_params and hparam.get("required"):
            issues.append(f"{op_key}: added new required parameter {key[0]}:{key[1]}")
    return issues


def _check_request_body(
    op_key: str,
    base_spec: dict[str, Any],
    head_spec: dict[str, Any],
    base_op: dict[str, Any],
    head_op: dict[str, Any],
) -> list[str]:
    issues: list[str] = []
    base_body = base_op.get("requestBody") or {}
    head_body = head_op.get("requestBody") or {}
    if not base_body.get("required") and head_body.get("required"):
        issues.append(f"{op_key}: requestBody became required")
    base_schema = _json_schema(base_spec, base_body)
    head_schema = _json_schema(head_spec, head_body)
    if not base_schema or not head_schema:
        return issues
    base_req = set(base_schema.get("required") or [])
    head_req = set(head_schema.get("required") or [])
    for field in sorted(head_req - base_req):
        issues.append(f"{op_key}: request body field '{field}' became required")
    base_props = base_schema.get("properties") or {}
    head_props = head_schema.get("properties") or {}
    for prop, bprop_raw in base_props.items():
        if prop not in head_props:
            continue
        bprop = _resolve_ref(base_spec, bprop_raw)
        hprop = _resolve_ref(head_spec, head_props[prop])
        benum = bprop.get("enum")
        henum = hprop.get("enum")
        if isinstance(benum, list) and isinstance(henum, list):
            removed = [v for v in benum if v not in henum]
            if removed:
                issues.append(f"{op_key}: request field '{prop}' removed enum value(s) {removed}")
    return issues


def _check_responses(
    op_key: str,
    base_spec: dict[str, Any],
    head_spec: dict[str, Any],
    base_op: dict[str, Any],
    head_op: dict[str, Any],
) -> list[str]:
    issues: list[str] = []
    base_resps = base_op.get("responses") or {}
    head_resps = head_op.get("responses") or {}
    for code, bresp in base_resps.items():
        if not str(code).startswith("2"):
            continue
        if code not in head_resps:
            issues.append(f"{op_key}: removed 2xx response status {code}")
            continue
        bschema = _json_schema(base_spec, bresp)
        hschema = _json_schema(head_spec, head_resps[code])
        bprops = bschema.get("properties") or {}
        hprops = hschema.get("properties") or {}
        for prop in sorted(bprops):
            if prop not in hprops:
                issues.append(f"{op_key}: response {code} removed property '{prop}'")
    return issues


def find_breaking_changes(base_spec: dict[str, Any], head_spec: dict[str, Any]) -> list[str]:
    """Return a list of human-readable breaking API changes between base_spec and head_spec."""
    issues: list[str] = []
    base_paths = base_spec.get("paths") or {}
    head_paths = head_spec.get("paths") or {}
    for path, bpath_item in sorted(base_paths.items()):
        if path not in head_paths:
            issues.append(f"Removed path {path}")
            continue
        hpath_item = head_paths[path]
        for method in _HTTP_METHODS:
            if method not in bpath_item:
                continue
            op_key = f"{method.upper()} {path}"
            if method not in hpath_item:
                issues.append(f"Removed operation {op_key}")
                continue
            base_op = bpath_item[method]
            head_op = hpath_item[method]
            issues.extend(_check_parameters(op_key, base_op, head_op))
            issues.extend(_check_request_body(op_key, base_spec, head_spec, base_op, head_op))
            issues.extend(_check_responses(op_key, base_spec, head_spec, base_op, head_op))
    return issues


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("Usage: check_openapi_compat.py <base_openapi.json> <head_openapi.json>", file=sys.stderr)
        return 2
    base_spec = json.loads(pathlib.Path(args[0]).read_text(encoding="utf-8"))
    head_spec = json.loads(pathlib.Path(args[1]).read_text(encoding="utf-8"))
    issues = find_breaking_changes(base_spec, head_spec)
    if issues:
        for issue in issues:
            print(f"BREAKING: {issue}")
        print(f"{len(issues)} breaking OpenAPI change(s) detected")
        return 1
    print("0 breaking OpenAPI changes detected (OpenAPI 3.1 compatible)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
