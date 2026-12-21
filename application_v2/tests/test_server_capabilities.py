"""Tests for Web/REST/MCP editable server capabilities & agent restart persistence."""

from __future__ import annotations

import pytest

from xgpu.compute.capabilities import (
    apply_agent_capabilities,
    list_capability_catalog,
    merge_provisioned_capabilities,
    normalize_capabilities,
)
from xgpu.compute.models import Server, ServerStatus, ServerType
from xgpu.errors import InvalidInputError


def test_normalize_capabilities_dedup_sort_and_validate():
    assert normalize_capabilities([" PyTorch-DDP ", "image-generation", "pytorch-ddp", ""]) == [
        "image-generation",
        "pytorch-ddp",
    ]
    with pytest.raises(InvalidInputError):
        normalize_capabilities(["bad capability!"])
    with pytest.raises(InvalidInputError):
        normalize_capabilities(["../escape"])


def test_capability_catalog_includes_ai_render_and_serving():
    catalog = list_capability_catalog()
    by_name = {item["name"]: item for item in catalog}
    assert by_name["inference-server"]["category"] == "AI"
    assert by_name["inference-server"]["internal"] is True
    assert by_name["image-generation"]["category"] == "AI"
    assert by_name["pytorch-ddp"]["category"] == "AI"
    assert by_name["blender-render"]["category"] == "RENDER"
    assert by_name["video-encode"]["category"] == "RENDER"


def test_agent_registration_preserves_operator_override():
    server = Server(
        user_id=1,
        name="gpu-01",
        type=ServerType.AI,
        description="",
        status=ServerStatus.ONLINE,
        token_hash="0" * 64,
    )
    # No override: agent report becomes effective capabilities.
    assert apply_agent_capabilities(server, ["batch-inference", "inference-server"]) == [
        "batch-inference",
        "inference-server",
    ]
    assert server.reported_capabilities == ["batch-inference", "inference-server"]

    # Operator override persists across subsequent agent re-registration.
    server.capabilities_override = ["batch-inference", "image-generation", "inference-server", "pytorch-ddp"]
    server.capabilities = list(server.capabilities_override)
    assert apply_agent_capabilities(server, ["batch-inference"]) == [
        "batch-inference",
        "image-generation",
        "inference-server",
        "pytorch-ddp",
    ]
    assert server.reported_capabilities == ["batch-inference"]

    # Provisioning merges and retains override across restarts.
    merged = merge_provisioned_capabilities(server, ["diloco", "lora-finetune"])
    assert "diloco" in merged and "lora-finetune" in merged
    assert server.capabilities_override == merged


def test_capabilities_rest_and_mcp_flow(api):
    alice = api.user("alice")
    pat = api.client.post(
        "/tokens/pat",
        json={"name": "cap-admin", "scopes": ["servers:read", "servers:write"], "expires_in_hours": 1},
        headers=alice,
    ).json()["token"]
    pat_headers = {"Authorization": f"Bearer {pat}"}

    # Create a server with explicit initial capabilities
    created = api.client.post(
        "/servers",
        json={
            "name": "ai-node-cap-test",
            "type": "AI",
            "worker_type": "MASTER",
            "description": "test",
            "capabilities": ["batch-inference", "inference-server"],
        },
        headers=alice,
    )
    assert created.status_code == 200, created.text
    srv = created.json()
    sid = srv["id"]
    token = srv["token"]
    assert srv["capabilities"] == ["batch-inference", "inference-server"]
    assert srv["capabilities_override"] == ["batch-inference", "inference-server"]

    # Catalog endpoint returns AI + RENDER workloads
    cat_resp = api.client.get("/servers/capabilities/catalog", headers=pat_headers)
    assert cat_resp.status_code == 200, cat_resp.text
    cat_names = {item["name"] for item in cat_resp.json()}
    assert {"inference-server", "image-generation", "pytorch-ddp", "blender-render"}.issubset(cat_names)

    # Agent reports smaller set — operator override stays intact, reported_capabilities updates
    agent_self = api.client.put(
        "/agent/v1/self",
        json={"capabilities": ["batch-inference"]},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert agent_self.status_code == 200, agent_self.text
    assert agent_self.json()["capabilities"] == ["batch-inference", "inference-server"]

    # Incremental PATCH add + remove
    patched = api.client.patch(
        f"/servers/{sid}/capabilities",
        json={"add": ["pytorch-ddp", "image-generation"], "remove": ["batch-inference"]},
        headers=pat_headers,
    )
    assert patched.status_code == 200, patched.text
    body = patched.json()
    assert body["capabilities"] == ["image-generation", "inference-server", "pytorch-ddp"]
    assert body["reported_capabilities"] == ["batch-inference"]
    assert body["capabilities_override"] == ["image-generation", "inference-server", "pytorch-ddp"]

    # MCP compute.update_server_capabilities works end-to-end
    mcp_resp = api.client.post(
        "/mcp",
        json={
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "compute.update_server_capabilities",
                "arguments": {"server_id": sid, "add": ["lora-finetune"]},
            },
        },
        headers=pat_headers,
    )
    assert mcp_resp.status_code == 200, mcp_resp.text
    mcp_payload = mcp_resp.json()["result"]
    assert not mcp_payload.get("isError"), mcp_payload
    assert "lora-finetune" in mcp_payload["structuredContent"]["server"]["capabilities"]

    # PUT /servers/{id} with capabilities=null resets to agent-reported
    put_reset = api.client.put(
        f"/servers/{sid}",
        json={"capabilities": None},
        headers=alice,
    )
    assert put_reset.status_code == 200, put_reset.text
    reset_body = put_reset.json()
    assert reset_body["capabilities"] == ["batch-inference"]
    assert reset_body["capabilities_override"] is None
    assert reset_body["reported_capabilities"] == ["batch-inference"]

    # PATCH reset_to_agent also works after another override
    api.client.patch(f"/servers/{sid}/capabilities", json={"capabilities": ["pytorch-ddp"]}, headers=pat_headers)
    patch_reset = api.client.patch(
        f"/servers/{sid}/capabilities",
        json={"reset_to_agent": True},
        headers=pat_headers,
    )
    assert patch_reset.status_code == 200, patch_reset.text
    assert patch_reset.json()["capabilities"] == ["batch-inference"]
    assert patch_reset.json()["capabilities_override"] is None
