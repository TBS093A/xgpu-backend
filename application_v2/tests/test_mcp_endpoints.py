"""Tests for built-in Core MCP inference endpoint tools (create, list, invoke, delete)."""

from __future__ import annotations


def test_mcp_core_tools_endpoints_lifecycle_and_scopes(api):
    alice = api.user("alice")
    model = api.ai_model(alice, ("config.json", "model.safetensors", "tokenizer.json"), name="qwen-mcp-test")

    # Scoped PAT with inference:invoke only sees list/invoke, NOT create/delete
    invoker_pat = api.client.post(
        "/tokens/pat",
        json={"name": "ep-invoker", "scopes": ["inference:invoke"], "expires_in_hours": 1},
        headers=alice,
    ).json()["token"]
    invoker_headers = {"Authorization": f"Bearer {invoker_pat}"}

    tl_inv = api.client.post("/mcp", json={"id": 1, "method": "tools/list"}, headers=invoker_headers).json()
    inv_names = [t["name"] for t in tl_inv["result"]["tools"]]
    assert "endpoints.list_endpoints" in inv_names
    assert "endpoints.invoke_endpoint" in inv_names
    assert "endpoints.create_endpoint" not in inv_names

    # Full endpoint PAT with endpoints:manage + inference:invoke can create, list, invoke, delete
    mgr_pat = api.client.post(
        "/tokens/pat",
        json={"name": "ep-mgr", "scopes": ["endpoints:manage", "inference:invoke"], "expires_in_hours": 1},
        headers=alice,
    ).json()["token"]
    mgr_headers = {"Authorization": f"Bearer {mgr_pat}"}

    created = api.client.post(
        "/mcp",
        json={
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "endpoints.create_endpoint",
                "arguments": {
                    "name": "mcp-qwen-live",
                    "min_replicas": 1,
                    "max_replicas": 1,
                    "params": {
                        "ai_model_id": model["id"],
                        "task": "text-generation",
                        "runtime": "simple-transformers",
                        "device": "CPU",
                    },
                },
            },
        },
        headers=mgr_headers,
    ).json()
    assert "error" not in created, created
    ep = created["result"]["structuredContent"]["endpoint"]
    assert ep["name"] == "mcp-qwen-live"
    assert ep["min_replicas"] == 1

    listed = api.client.post(
        "/mcp",
        json={"id": 3, "method": "tools/call", "params": {"name": "endpoints.list_endpoints", "arguments": {}}},
        headers=invoker_headers,
    ).json()
    assert "error" not in listed, listed
    assert [e["id"] for e in listed["result"]["structuredContent"]["items"]] == [ep["id"]]

    # Invoke with wait_seconds=0 queues request cleanly without blocking
    invoked = api.client.post(
        "/mcp",
        json={
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "endpoints.invoke_endpoint",
                "arguments": {"endpoint_id": "mcp-qwen-live", "input": {"prompt": "hi"}, "wait_seconds": 0},
            },
        },
        headers=invoker_headers,
    ).json()
    assert "error" not in invoked, invoked
    assert invoked["result"]["structuredContent"]["status"] == "PENDING"
    assert invoked["result"]["structuredContent"]["endpoint_id"] == ep["id"]

    # Delete endpoint via MCP
    deleted = api.client.post(
        "/mcp",
        json={
            "id": 5,
            "method": "tools/call",
            "params": {"name": "endpoints.delete_endpoint", "arguments": {"endpoint_id": ep["id"]}},
        },
        headers=mgr_headers,
    ).json()
    assert "error" not in deleted, deleted
    assert deleted["result"]["structuredContent"]["deleted"] is True
