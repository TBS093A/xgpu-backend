"""Tests for Stage E2: PLG02 (Registry/DAG/Health), PLG03 (Bounded Delegation),
PLG04 (Unified Async Operations), PLG05 (Core MCP Aggregator), and INF01 Core Host Import."""

from __future__ import annotations

import pytest

from xgpu.plugins.delegation import DelegationError, issue_delegation_token, verify_delegation_token
from xgpu.plugins.transport import FakePluginTransport, PluginExecutionResult, PluginHealthResult


def _infra_manifest(version: str = "1.0.0") -> dict:
    return {
        "schema_version": "1",
        "id": "xgpu-infra",
        "name": "XGPU Infra Plugin",
        "version": version,
        "kind": "integration",
        "core_api_range": ">=2.0.0,<3.0.0",
        "tool_namespace": "infra",
        "scopes": ["infra:read", "infra:import", "infra:destroy"],
        "capabilities": [
            {
                "name": "infra.inventory.read",
                "version": "1.0.0",
                "required_scopes": ["infra:read"],
            },
            {
                "name": "infra.machine.destroy",
                "version": "1.0.0",
                "required_scopes": ["infra:destroy"],
            },
        ],
        "operations": [
            {
                "name": "infra.list_machines",
                "summary": "List discovered local machines",
                "mode": "sync",
                "mutating": False,
                "required_scopes": ["infra:read"],
                "input_schema": {"type": "object", "properties": {"site": {"type": "string"}}},
            },
            {
                "name": "infra.sync_inventory",
                "summary": "Synchronize local-lab host inventory into Core",
                "mode": "async",
                "mutating": True,
                "idempotent": True,
                "default_deadline_seconds": 120,
                "required_scopes": ["infra:import"],
                "input_schema": {
                    "type": "object",
                    "required": ["site"],
                    "properties": {"site": {"type": "string"}},
                },
            },
            {
                "name": "infra.destroy_machine",
                "summary": "Destroy a managed machine",
                "mode": "async",
                "mutating": True,
                "required_scopes": ["infra:destroy"],
                "input_schema": {
                    "type": "object",
                    "required": ["machine_id"],
                    "properties": {"machine_id": {"type": "string"}},
                },
            },
        ],
        "data_ownership": [
            {"resource": "machines", "owner": "plugin_db", "sync_via": "core_api"},
        ],
    }


def _harness_manifest() -> dict:
    return {
        "schema_version": "1",
        "id": "xgpu-harness",
        "name": "XGPU Harness Plugin",
        "version": "1.0.0",
        "kind": "integration",
        "core_api_range": ">=2.0.0,<3.0.0",
        "tool_namespace": "harness",
        "scopes": ["harness:run", "harness:read"],
        "requires": [
            {
                "plugin_id": "xgpu-infra",
                "version_range": ">=1.0.0,<2.0.0",
                "required_capabilities": ["infra.inventory.read"],
                "inherit_permissions": False,
            }
        ],
        "operations": [
            {
                "name": "harness.deploy_bot",
                "summary": "Deploy a governed harness bot onto a target",
                "mode": "async",
                "mutating": True,
                "required_scopes": ["harness:run"],
                "input_schema": {
                    "type": "object",
                    "required": ["target_id"],
                    "properties": {"target_id": {"type": "string"}},
                },
            }
        ],
    }


def _scoped_sa_headers(api, root_headers, project_id: int, scopes: list[str], name: str = "ci-bot") -> dict:
    sa = api.client.post(
        f"/projects/{project_id}/service-accounts",
        json={"name": name, "scopes": scopes},
        headers=root_headers,
    )
    assert sa.status_code == 201, sa.text
    tok = api.client.post(
        f"/projects/{project_id}/service-accounts/{sa.json()['id']}/tokens",
        json={"name": "t1", "scopes": scopes, "expires_in_hours": 24},
        headers=root_headers,
    )
    assert tok.status_code == 201, tok.text
    return {"Authorization": f"Bearer {tok.json()['token']}"}


def _project_for(api, headers, slug: str = "e2-lab") -> int:
    org = api.client.post("/organizations", json={"name": f"Org {slug}", "slug": f"org-{slug}"}, headers=headers)
    assert org.status_code == 201, org.text
    proj = api.client.post(
        f"/organizations/{org.json()['id']}/projects",
        json={"name": f"Proj {slug}", "slug": f"proj-{slug}"},
        headers=headers,
    )
    assert proj.status_code == 201, proj.text
    return proj.json()["id"]


# --- PLG02: Registry, Dependency DAG, Lifecycle & Health ---------------------------------------


def test_plg02_dependency_dag_disable_impact_and_degraded_health_does_not_stop_jobs(api):
    transport = FakePluginTransport()
    api.client.app.state.plugin_transport = transport
    root = api.login("root", "root-password")

    # Register harness first (depends on xgpu-infra) -> enabling MUST fail with 409
    r_har = api.client.post(
        "/plugins/register",
        json={"manifest": _harness_manifest(), "base_url": "http://harness.local"},
        headers=root,
    )
    assert r_har.status_code == 201, r_har.text
    blocked_enable = api.client.post("/plugins/xgpu-harness/enable", headers=root)
    assert blocked_enable.status_code == 409
    assert blocked_enable.json()["detail"]["unmet_dependencies"][0]["plugin_id"] == "xgpu-infra"

    # Register & enable xgpu-infra -> now xgpu-harness enables cleanly
    r_inf = api.client.post(
        "/plugins/register",
        json={"manifest": _infra_manifest(), "base_url": "http://infra.local"},
        headers=root,
    )
    assert r_inf.status_code == 201, r_inf.text
    assert api.client.post("/plugins/xgpu-infra/enable", headers=root).status_code == 200
    assert api.client.post("/plugins/xgpu-harness/enable", headers=root).status_code == 200

    # Disabling xgpu-infra without cascade is blocked (dependent xgpu-harness is active)
    impact = api.client.get("/plugins/xgpu-infra/impact", headers=root).json()
    assert impact["enabled_dependents"] == ["xgpu-harness"] and impact["can_disable_without_cascade"] is False
    refused_disable = api.client.post("/plugins/xgpu-infra/disable", json={"cascade": False}, headers=root)
    assert refused_disable.status_code == 409

    # Start a real job on a compute node; then simulate xgpu-infra process crash -> DEGRADED, job keeps running!
    alice = api.user("alice")
    node = api.server(alice, capabilities=("blender-render",))
    job = api.client.post(
        "/jobs",
        json={
            "workload_type": "blender-render",
            "params": {"model_id": api.blend_model(alice)["id"], "frame_start": 1, "frame_end": 1},
        },
        headers=alice,
    ).json()
    api.schedule()
    (assign,) = api.heartbeat(node)["assignments"]
    api.event(node, assign["attempt_id"], status="RUNNING")

    transport.health_overrides["http://infra.local"] = PluginHealthResult(
        healthy=False, status_code=None, detail="ConnectionRefusedError: infra down"
    )
    hc = api.client.post("/plugins/xgpu-infra/health-check", headers=root)
    assert hc.status_code == 200
    assert hc.json()["state"] == "DEGRADED"
    assert hc.json()["health_status"] == "UNREACHABLE"
    assert "ConnectionRefusedError" in hc.json()["last_error"]
    assert api.job(alice, job["id"])["status"] == "RUNNING"  # core jobs unaffected!

    # Recovery brings infra back to ENABLED + HEALTHY
    transport.health_overrides["http://infra.local"] = PluginHealthResult(healthy=True, status_code=200)
    rec = api.client.post("/plugins/xgpu-infra/health-check", headers=root)
    assert rec.json()["state"] == "ENABLED" and rec.json()["health_status"] == "HEALTHY"


# --- PLG03: Bounded Delegation & Capability Invocations ----------------------------------------


def test_plg03_bounded_delegation_blocks_destroy_and_cross_project_or_expired_tokens(api):
    transport = FakePluginTransport()
    api.client.app.state.plugin_transport = transport
    root = api.login("root", "root-password")
    proj_a = _project_for(api, root, "plg03-a")
    proj_b = _project_for(api, root, "plg03-b")

    api.client.post("/plugins/register", json={"manifest": _infra_manifest(), "base_url": "http://infra.local"}, headers=root)
    api.client.post("/plugins/register", json={"manifest": _harness_manifest(), "base_url": "http://harness.local"}, headers=root)
    api.client.post("/plugins/xgpu-infra/enable", headers=root)
    api.client.post("/plugins/xgpu-harness/enable", headers=root)

    # Scoped SA has infra:read and harness:run, NEVER infra:destroy
    sa_headers = _scoped_sa_headers(api, root, proj_a, ["infra:read", "harness:run"])

    # Allowed capability invocation: harness -> infra.inventory.read
    ok = api.client.post(
        "/plugins/xgpu-infra/capabilities/infra.inventory.read",
        json={"payload": {"site": "local-lab"}, "caller_plugin_id": "xgpu-harness", "project_id": proj_a},
        headers={**sa_headers, "X-Request-Id": "corr-plg03-1"},
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["correlation_id"] == "corr-plg03-1"
    last_call = transport.calls[-1]
    claims = verify_delegation_token(
        last_call["delegation_token"],
        expected_audience="xgpu-infra",
        expected_project_id=proj_a,
        required_scopes=["infra:read"],
    )
    assert claims.caller_plugin_id == "xgpu-harness"
    assert claims.actor_type == "service_account"
    assert claims.correlation_id == "corr-plg03-1"

    # Harness tries to invoke infra.machine.destroy -> FORBIDDEN (not in required_capabilities & no infra:destroy!)
    denied_destroy = api.client.post(
        "/plugins/xgpu-infra/capabilities/infra.machine.destroy",
        json={"payload": {"machine_id": "m1"}, "caller_plugin_id": "xgpu-harness", "project_id": proj_a},
        headers=sa_headers,
    )
    assert denied_destroy.status_code == 403

    # Direct API call to another project is rejected (403)
    cross_proj = api.client.post(
        "/plugins/xgpu-infra/capabilities/infra.inventory.read",
        json={"payload": {}, "caller_plugin_id": "xgpu-harness", "project_id": proj_b},
        headers=sa_headers,
    )
    assert cross_proj.status_code == 403

    # Direct delegation token verification rejects expired token, wrong audience, wrong project, missing scope
    expired = issue_delegation_token(
        audience="xgpu-infra",
        actor_type="service_account",
        actor_id="1",
        project_id=proj_a,
        scopes=["infra:read"],
        correlation_id="c",
        ttl_seconds=5,
        now_ts=1_000,
    )
    with pytest.raises(DelegationError, match="expired"):
        verify_delegation_token(expired, expected_audience="xgpu-infra", now_ts=1_010)
    with pytest.raises(DelegationError, match="audience"):
        verify_delegation_token(expired, expected_audience="xgpu-other", now_ts=1_001)
    with pytest.raises(DelegationError, match="project"):
        verify_delegation_token(expired, expected_audience="xgpu-infra", expected_project_id=proj_b, now_ts=1_001)
    with pytest.raises(DelegationError, match="scope"):
        verify_delegation_token(expired, expected_audience="xgpu-infra", required_scopes=["infra:destroy"], now_ts=1_001)


# --- PLG04: Unified Async Operations, Idempotency & Callbacks ----------------------------------


def test_plg04_async_operation_idempotency_callback_and_cancel_semantics(api):
    transport = FakePluginTransport()
    transport.operation_handlers["infra.sync_inventory"] = lambda **_kw: PluginExecutionResult(
        status="RUNNING",
        steps=[{"name": "scan_hosts", "status": "RUNNING"}],
        progress=0.25,
        logs_url="http://infra.local/logs/op-1",
    )
    api.client.app.state.plugin_transport = transport
    root = api.login("root", "root-password")
    proj = _project_for(api, root, "plg04")
    api.client.post("/plugins/register", json={"manifest": _infra_manifest(), "base_url": "http://infra.local"}, headers=root)
    api.client.post("/plugins/xgpu-infra/enable", headers=root)

    # Duplicate submit with same idempotency_key returns the exact same operation
    body = {"operation_name": "infra.sync_inventory", "input": {"site": "local-lab"}, "idempotency_key": "k-1", "project_id": proj}
    op1 = api.client.post("/plugins/operations", json=body, headers=root)
    op2 = api.client.post("/plugins/operations", json=body, headers=root)
    assert op1.status_code == 200 and op2.status_code == 200
    # the plugin call is bounded by the operation's deadline, not the transport default (10 s)
    assert transport.calls[-1]["timeout_seconds"] == 120
    assert op1.json()["id"] == op2.json()["id"]
    assert op1.json()["status"] == "RUNNING"
    assert op1.json()["cancel_semantics"] == "best_effort_no_auto_rollback"

    # Plugin sends authenticated callback completing the operation
    op_id = op1.json()["id"]
    tok = transport.calls[-1]["delegation_token"]
    cb = api.client.post(
        f"/plugins/operations/{op_id}/callback",
        json={"status": "SUCCEEDED", "progress": 1.0, "output": {"imported": 2}},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert cb.status_code == 200 and cb.json()["status"] == "SUCCEEDED"
    assert cb.json()["output_payload"] == {"imported": 2}

    # Terminal state is durable and immutable (409 on second callback)
    cb_again = api.client.post(
        f"/plugins/operations/{op_id}/callback",
        json={"status": "FAILED", "error": "late error"},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert cb_again.status_code == 409

    # Cancel a fresh running operation
    op3 = api.client.post(
        "/plugins/operations",
        json={"operation_name": "infra.sync_inventory", "input": {"site": "lab-2"}, "idempotency_key": "k-2", "project_id": proj},
        headers=root,
    ).json()
    cancelled = api.client.post(f"/plugins/operations/{op3['id']}/cancel", json={"reason": "user abort"}, headers=root)
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "CANCELLED"


# --- PLG05: Unified Core MCP Aggregator --------------------------------------------------------


def test_plg05_mcp_aggregates_enabled_plugins_enforces_scopes_and_rechecks_on_call(api):
    transport = FakePluginTransport()
    transport.operation_handlers["infra.sync_inventory"] = lambda **_kw: PluginExecutionResult(
        status="RUNNING", progress=0.1
    )
    api.client.app.state.plugin_transport = transport
    root = api.login("root", "root-password")
    proj = _project_for(api, root, "plg05")

    api.client.post("/plugins/register", json={"manifest": _infra_manifest(), "base_url": "http://infra.local"}, headers=root)
    api.client.post("/plugins/register", json={"manifest": _harness_manifest(), "base_url": "http://harness.local"}, headers=root)
    api.client.post("/plugins/xgpu-infra/enable", headers=root)

    # Read+import SA (NO infra:destroy, NO harness:run)
    sa_headers = _scoped_sa_headers(api, root, proj, ["infra:read", "infra:import"])

    init = api.client.post("/mcp", json={"id": 1, "method": "initialize"}, headers=sa_headers).json()
    assert init["result"]["capabilities"]["tools"]["listChanged"] is True

    # tools/list exposes ONLY allowed infra tools (no destroy_machine, no disabled harness)
    tl1 = api.client.post("/mcp", json={"id": 2, "method": "tools/list"}, headers=sa_headers).json()
    names1 = [t["name"] for t in tl1["result"]["tools"]]
    assert names1 == ["infra.list_machines", "infra.sync_inventory"]
    rev1 = tl1["result"]["catalogVersion"]

    # Direct tools/call for unauthorized infra.destroy_machine MUST be blocked even if guessed/cached!
    denied = api.client.post(
        "/mcp",
        json={"id": 3, "method": "tools/call", "params": {"name": "infra.destroy_machine", "arguments": {"machine_id": "m1"}}},
        headers=sa_headers,
    ).json()
    assert denied["error"]["code"] == -32003 and denied["error"]["data"]["http_status"] == 403

    # Async tool call returns operation_id + poll_url consistent with REST /plugins/operations/{id}
    call_async = api.client.post(
        "/mcp",
        json={
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "infra.sync_inventory",
                "arguments": {"site": "local-lab"},
                "idempotency_key": "mcp-sync-1",
                "project_id": proj,
            },
        },
        headers=sa_headers,
    ).json()
    structured = call_async["result"]["structuredContent"]
    assert structured["status"] == "RUNNING" and structured["operation_id"]
    op_rest = api.client.get(structured["poll_url"], headers=root)
    assert op_rest.status_code == 200 and op_rest.json()["id"] == structured["operation_id"]

    # Enabling harness bumps catalogVersion and adds harness.deploy_bot for authorized actors; disabling blocks cached call
    api.client.post("/plugins/xgpu-harness/enable", headers=root)
    tl_root = api.client.post("/mcp", json={"id": 5, "method": "tools/list"}, headers=root).json()
    assert tl_root["result"]["catalogVersion"] > rev1
    assert "harness.deploy_bot" in [t["name"] for t in tl_root["result"]["tools"]]

    api.client.post("/plugins/xgpu-harness/disable", json={}, headers=root)
    stale_call = api.client.post(
        "/mcp",
        json={"id": 6, "method": "tools/call", "params": {"name": "harness.deploy_bot", "arguments": {"target_id": "t1"}}},
        headers=root,
    ).json()
    assert "error" in stale_call and stale_call["error"]["data"]["http_status"] == 409


# --- INF01: Core External Host Import API ------------------------------------------------------


def _enable_infra(api, root) -> None:
    """Import provenance requires the plugin to be installed and enabled (it declares machines/core_api)."""
    reg = api.client.post("/plugins/register", json={"manifest": _infra_manifest(), "base_url": "http://infra.local"}, headers=root)
    assert reg.status_code in (200, 201), reg.text
    assert api.client.post("/plugins/xgpu-infra/enable", headers=root).status_code == 200


def _host(project_id: int | None, uid: str = "local-vm-01", **extra) -> dict:
    return {
        "external_plugin_id": "xgpu-infra",
        "external_uid": uid,
        "name": "lab-gpu-vm-01",
        "site": "local-lab",
        "management_mode": "observe-only",
        "project_id": project_id,
        **extra,
    }


def test_inf01_core_host_import_is_idempotent_respects_observe_only_and_preserves_offline(api):
    root = api.login("root", "root-password")
    proj = _project_for(api, root, "inf01")
    _enable_infra(api, root)

    payload = {
        "external_plugin_id": "xgpu-infra",
        "external_uid": "local-vm-01",
        "external_resource_version": "rev-1",
        "name": "lab-gpu-vm-01",
        "site": "local-lab",
        "management_mode": "observe-only",
        "project_id": proj,
        "gpu": [{"name": "RTX 4090", "memory": 24576, "uuid": "GPU-LAB-01"}],
        "online": True,
    }
    first = api.client.post("/compute/v1/import-host", json=payload, headers=root)
    assert first.status_code == 200, first.text
    b1 = first.json()
    assert b1["created"] is True
    assert b1["agent_token"] is None  # observe-only never installs an agent!
    assert b1["server"]["lifecycle_state"] == "CORDONED"
    assert b1["server"]["management_mode"] == "observe-only"
    assert b1["server"]["external_uid"] == "local-vm-01"

    # Re-sync is idempotent (same server id, updated revision, offline does NOT delete machine)
    payload["external_resource_version"] = "rev-2"
    payload["online"] = False
    second = api.client.post("/compute/v1/import-host", json=payload, headers=root)
    assert second.status_code == 200, second.text
    b2 = second.json()
    assert b2["created"] is False
    assert b2["server"]["id"] == b1["server"]["id"]
    assert b2["server"]["external_resource_version"] == "rev-2"
    assert b2["server"]["status"] == "OFFLINE"


def test_inf01_import_provenance_is_bound_to_an_enabled_machine_owning_plugin_and_its_scope(api):
    root = api.login("root", "root-password")
    proj = _project_for(api, root, "inf01-prov")

    # not installed: nobody can import in its name
    assert api.client.post("/compute/v1/import-host", json=_host(proj), headers=root).status_code == 403

    _enable_infra(api, root)
    # servers:write alone no longer lets a credential claim to be xgpu-infra
    writer = _scoped_sa_headers(api, root, proj, ["servers:write"], name="writer")
    spoof = api.client.post("/compute/v1/import-host", json=_host(proj), headers=writer)
    assert spoof.status_code == 403 and "infra:import" in spoof.text

    infra_sa = _scoped_sa_headers(api, root, proj, ["servers:write", "infra:import"], name="infra")
    ok = api.client.post("/compute/v1/import-host", json=_host(proj), headers=infra_sa)
    assert ok.status_code == 200, ok.text

    # the plugin is disabled: its provenance is no longer accepted
    assert api.client.post("/plugins/xgpu-infra/disable", headers=root).status_code == 200
    assert api.client.post("/compute/v1/import-host", json=_host(proj), headers=infra_sa).status_code == 403


def test_inf01_reimport_cannot_take_over_or_move_another_projects_host(api):
    root = api.login("root", "root-password")
    proj_a = _project_for(api, root, "inf01-a")
    proj_b = _project_for(api, root, "inf01-b")
    _enable_infra(api, root)
    sa_a = _scoped_sa_headers(api, root, proj_a, ["servers:write", "infra:import"], name="infra-a")
    sa_b = _scoped_sa_headers(api, root, proj_b, ["servers:write", "infra:import"], name="infra-b")

    created = api.client.post("/compute/v1/import-host", json=_host(proj_a), headers=sa_a)
    assert created.status_code == 200, created.text
    server_id = created.json()["server"]["id"]

    # project B's credential re-imports the same (plugin, uid): conflict, the host stays untouched
    takeover = api.client.post(
        "/compute/v1/import-host", json=_host(proj_b, name="hijacked", management_mode="managed"), headers=sa_b
    )
    assert takeover.status_code == 409
    # ... also without naming a project (the credential's own project applies)
    assert api.client.post("/compute/v1/import-host", json=_host(None), headers=sa_b).status_code == 409

    # an admin cannot move it to another project through the import either
    move = api.client.post("/compute/v1/import-host", json=_host(proj_b), headers=root)
    assert move.status_code == 409

    server = api.client.get(f"/servers/{server_id}", headers=root)
    assert server.status_code == 200, server.text
    assert server.json()["name"] == "lab-gpu-vm-01"
    assert server.json()["management_mode"] == "observe-only"


def test_inf01_reimport_emits_refresh_and_audits_mode_changes_only(api):
    root = api.login("root", "root-password")
    proj = _project_for(api, root, "inf01-audit")
    _enable_infra(api, root)

    assert api.client.post("/compute/v1/import-host", json=_host(proj), headers=root).status_code == 200
    # a plain re-sync (freshness only) is not audited
    assert api.client.post("/compute/v1/import-host", json=_host(proj), headers=root).status_code == 200
    events = api.client.get("/audit/events?action=server.import_updated", headers=root).json()["items"]
    assert events == []

    promoted = api.client.post("/compute/v1/import-host", json=_host(proj, management_mode="execution"), headers=root)
    assert promoted.status_code == 200, promoted.text
    events = api.client.get("/audit/events?action=server.import_updated", headers=root).json()["items"]
    assert len(events) == 1
    assert events[0]["before"]["management_mode"] == "observe-only"
    assert events[0]["after"]["management_mode"] == "execution"
