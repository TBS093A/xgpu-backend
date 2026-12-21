"""Tests for remote backend-to-agent runtime/image/tool provisioning (REST, heartbeat, agent events, MCP)."""

from __future__ import annotations


def test_server_provisioning_end_to_end_rest_heartbeat_and_events(api):
    alice = api.user("alice")
    bob = api.user("bob")
    node = api.server(alice, capabilities=("batch-inference",))

    # Other user cannot provision Alice's node
    denied = api.client.post(
        f"/servers/{node['id']}/provisions",
        json={"kind": "python_runtime", "preset": "ai-default"},
        headers=bob,
    )
    assert denied.status_code == 403

    # Flag/shell injection in package specifiers is rejected (422)
    bad_pkg = api.client.post(
        f"/servers/{node['id']}/provisions",
        json={"kind": "python_runtime", "preset": "custom", "packages": ["--index-url=http://evil.local"]},
        headers=alice,
    )
    assert bad_pkg.status_code == 422

    # Create ai-default provision with an extra package
    created = api.client.post(
        f"/servers/{node['id']}/provisions",
        json={"kind": "python_runtime", "preset": "ai-default", "packages": ["einops==0.8.0"]},
        headers=alice,
    )
    assert created.status_code == 200, created.text
    prov = created.json()
    assert prov["status"] == "PENDING"
    assert "einops==0.8.0" in prov["spec"]["python"]["packages"]
    assert any(p.startswith("transformers==") for p in prov["spec"]["python"]["packages"])

    # Agent heartbeat delivers the PENDING directive
    hb1 = api.heartbeat(node)
    assert len(hb1["provisions"]) == 1
    assert hb1["provisions"][0]["id"] == prov["id"]
    assert hb1["provisions"][0]["kind"] == "python_runtime"
    assert hb1["provisions"][0]["python"]["torch"]

    # Agent reports RUNNING -> no longer returned as PENDING in subsequent heartbeats
    agent_headers = node["agent"]
    r_run = api.client.post(
        f"/agent/v1/provisions/{prov['id']}/events",
        json={"status": "RUNNING", "log_lines": ["xgpu-agent: building venv"]},
        headers=agent_headers,
    )
    assert r_run.status_code == 200 and r_run.json()["status"] == "RUNNING"
    assert api.heartbeat(node)["provisions"] == []

    # Agent reports SUCCEEDED with interpreter & venv_key
    r_done = api.client.post(
        f"/agent/v1/provisions/{prov['id']}/events",
        json={
            "status": "SUCCEEDED",
            "log_lines": ["xgpu-agent: venv ready"],
            "result": {"venv_key": "py3.11-test", "interpreter": "/work/python/envs/py3.11-test/bin/python"},
        },
        headers=agent_headers,
    )
    assert r_done.status_code == 200 and r_done.json()["status"] == "SUCCEEDED"

    # Owner reads status, logs, and history; Bob is denied
    polled = api.client.get(f"/servers/provisions/{prov['id']}", headers=alice)
    assert polled.status_code == 200
    body = polled.json()
    assert body["status"] == "SUCCEEDED"
    assert "venv ready" in body["log_tail"]
    assert body["result"]["venv_key"] == "py3.11-test"
    for cap in ("batch-inference", "inference-server", "image-generation", "lora-finetune", "pytorch-ddp", "diloco"):
        assert cap in body["result"]["enabled_capabilities"]
    srv = api.client.get(f"/servers/{node['id']}", headers=alice).json()
    for cap in ("batch-inference", "inference-server", "image-generation", "lora-finetune", "pytorch-ddp", "diloco"):
        assert cap in srv["capabilities"]
    assert api.client.get(f"/servers/provisions/{prov['id']}", headers=bob).status_code == 403

    history = api.client.get(f"/servers/{node['id']}/provisions", headers=alice)
    assert history.status_code == 200 and len(history.json()) == 1


def test_mcp_core_tools_provision_server_and_poll(api):
    alice = api.user("alice")
    node = api.server(alice, capabilities=("blender-render",))

    tl = api.client.post("/mcp", json={"id": 1, "method": "tools/list"}, headers=alice).json()
    names = [t["name"] for t in tl["result"]["tools"]]
    assert "compute.list_servers" in names
    assert "compute.provision_server" in names
    assert "compute.get_server_provision" in names

    # Scoped PAT with servers:read can list servers via both REST GET /servers and MCP compute.list_servers
    pat = api.client.post(
        "/tokens/pat",
        json={"name": "srv-reader", "scopes": ["servers:read"], "expires_in_hours": 1},
        headers=alice,
    )
    assert pat.status_code == 201, pat.text
    pat_headers = {"Authorization": f"Bearer {pat.json()['token']}"}
    rest_list = api.client.get("/servers", headers=pat_headers)
    assert rest_list.status_code == 200, rest_list.text
    assert [s["id"] for s in rest_list.json()["items"]] == [node["id"]]

    mcp_list = api.client.post(
        "/mcp",
        json={"id": 10, "method": "tools/call", "params": {"name": "compute.list_servers", "arguments": {}}},
        headers=pat_headers,
    ).json()
    assert "error" not in mcp_list, mcp_list
    assert [s["id"] for s in mcp_list["result"]["structuredContent"]["items"]] == [node["id"]]

    call = api.client.post(
        "/mcp",
        json={
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "compute.provision_server",
                "arguments": {"server_id": node["id"], "kind": "verify_tools", "tools": ["blender", "ffmpeg"]},
            },
        },
        headers=alice,
    ).json()
    assert "error" not in call, call
    prov = call["result"]["structuredContent"]["provision"]
    assert prov["kind"] == "verify_tools"
    assert prov["spec"]["tools"] == ["blender", "ffmpeg"]

    status_call = api.client.post(
        "/mcp",
        json={
            "id": 3,
            "method": "tools/call",
            "params": {"name": "compute.get_server_provision", "arguments": {"provision_id": prov["id"]}},
        },
        headers=alice,
    ).json()
    assert status_call["result"]["structuredContent"]["status"] == "PENDING"


def test_install_tools_provisioning_allowlist_and_auto_capabilities(api):
    alice = api.user("alice")
    node = api.server(alice, capabilities=("batch-inference",))

    # Disallowed tools and empty lists are rejected (422)
    assert (
        api.client.post(
            f"/servers/{node['id']}/provisions",
            json={"kind": "install_tools", "tools": ["bash"]},
            headers=alice,
        ).status_code
        == 422
    )
    assert (
        api.client.post(
            f"/servers/{node['id']}/provisions",
            json={"kind": "install_tools", "tools": []},
            headers=alice,
        ).status_code
        == 422
    )

    # Valid install_tools directive for blender + ffmpeg
    created = api.client.post(
        f"/servers/{node['id']}/provisions",
        json={"kind": "install_tools", "tools": ["Blender", "ffmpeg", "blender"]},
        headers=alice,
    )
    assert created.status_code == 200, created.text
    prov = created.json()
    assert prov["kind"] == "install_tools"
    assert prov["spec"] == {"tools": ["blender", "ffmpeg"]}

    hb = api.heartbeat(node)
    assert len(hb["provisions"]) == 1
    assert hb["provisions"][0]["kind"] == "install_tools"
    assert hb["provisions"][0]["tools"] == ["blender", "ffmpeg"]

    # Agent reports SUCCEEDED -> blender-render, blender-synthetic, video-encode auto-enabled
    done = api.client.post(
        f"/agent/v1/provisions/{prov['id']}/events",
        json={
            "status": "SUCCEEDED",
            "log_lines": ["xgpu-agent: installed blender", "xgpu-agent: installed ffmpeg"],
            "result": {"runner": "native", "tools": {"blender": "/tools/blender", "ffmpeg": "/tools/ffmpeg"}},
        },
        headers=node["agent"],
    )
    assert done.status_code == 200, done.text
    polled = api.client.get(f"/servers/provisions/{prov['id']}", headers=alice)
    assert polled.status_code == 200, polled.text
    enabled = polled.json()["result"]["enabled_capabilities"]
    for cap in ("batch-inference", "blender-render", "blender-synthetic", "video-encode"):
        assert cap in enabled

    srv = api.client.get(f"/servers/{node['id']}", headers=alice).json()
    for cap in ("batch-inference", "blender-render", "blender-synthetic", "video-encode"):
        assert cap in srv["capabilities"]

    # MCP compute.provision_server accepts kind="install_tools"
    mcp_call = api.client.post(
        "/mcp",
        json={
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "compute.provision_server",
                "arguments": {"server_id": node["id"], "kind": "install_tools", "tools": ["ffmpeg"]},
            },
        },
        headers=alice,
    ).json()
    assert "error" not in mcp_call, mcp_call
    assert mcp_call["result"]["structuredContent"]["provision"]["spec"] == {"tools": ["ffmpeg"]}
