"""Unit tests for the OpenAPI 3.1 backwards-compatibility breaking-change checker."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_openapi_compat.py"
_SPEC = importlib.util.spec_from_file_location("check_openapi_compat", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def _sample_spec() -> dict:
    return {
        "openapi": "3.1.0",
        "paths": {
            "/items": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "required": False}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/ItemList"}
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "mode": {"type": "string", "enum": ["fast", "safe"]},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"201": {"content": {"application/json": {"schema": {"type": "object"}}}}},
                },
            }
        },
        "components": {
            "schemas": {
                "ItemList": {
                    "type": "object",
                    "properties": {"items": {"type": "array"}, "total": {"type": "integer", "exclusiveMinimum": 0}},
                }
            }
        },
    }


def test_additive_openapi_31_changes_are_compatible() -> None:
    base = _sample_spec()
    head = _sample_spec()
    head["paths"]["/items"]["get"]["parameters"].append({"name": "cursor", "in": "query", "required": False})
    head["components"]["schemas"]["ItemList"]["properties"]["next_cursor"] = {"type": "string"}
    head["paths"]["/healthz"] = {"get": {"responses": {"200": {}}}}
    assert _MOD.find_breaking_changes(base, head) == []


def test_breaking_changes_are_detected() -> None:
    base = _sample_spec()
    head = _sample_spec()
    # 1. Remove a 2xx response field
    del head["components"]["schemas"]["ItemList"]["properties"]["total"]
    # 2. Add a new required request body field
    head["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"].append("owner")
    # 3. Narrow request enum
    head["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["mode"]["enum"] = ["fast"]
    # 4. Make optional query param required
    head["paths"]["/items"]["get"]["parameters"][0]["required"] = True

    issues = _MOD.find_breaking_changes(base, head)
    assert any("removed property 'total'" in msg for msg in issues)
    assert any("field 'owner' became required" in msg for msg in issues)
    assert any("removed enum value(s) ['safe']" in msg for msg in issues)
    assert any("query:limit became required" in msg for msg in issues)
