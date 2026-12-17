"""Tests for Hugging Face Hub model pulling (REST + hexagonal adapter + Core MCP tools)."""

from __future__ import annotations

import io
import time
import urllib.request

from xgpu.catalog.huggingface import HfFileEntry, HfModelSummary, _SafeHttpsRedirectHandler, select_repo_files
from xgpu.errors import AccessDeniedError, NotFoundError


class FakeHuggingFaceClient:
    """In-memory HuggingFaceClient double for deterministic PostgreSQL tests."""

    def __init__(
        self,
        repos: dict[str, dict[str, bytes]] | None = None,
        *,
        gated: set[str] | None = None,
        catalog: list[HfModelSummary] | None = None,
    ) -> None:
        self.repos: dict[str, dict[str, bytes]] = repos or {}
        self.gated: set[str] = gated or set()
        self.catalog: list[HfModelSummary] = catalog or []
        self.valid_token = "hf_secret_valid_token"
        self.seen_tokens: list[str | None] = []

    def search_models(
        self,
        query: str = "",
        *,
        task: str | None = None,
        limit: int = 12,
        token: str | None = None,
    ) -> list[HfModelSummary]:
        self.seen_tokens.append(token)
        needle = query.strip().lower()
        results: list[HfModelSummary] = []
        for item in self.catalog:
            if item.private and token != self.valid_token:
                continue
            if needle and needle not in item.repo_id.lower():
                continue
            if task and item.pipeline_tag != task:
                continue
            results.append(item)
        return results[:limit]

    def _check(self, repo_id: str, token: str | None) -> dict[str, bytes]:
        self.seen_tokens.append(token)
        if repo_id not in self.repos:
            raise NotFoundError(f"Hugging Face repository {repo_id!r} not found")
        if repo_id in self.gated and token != self.valid_token:
            raise AccessDeniedError(f"Hugging Face denied access to {repo_id!r}")
        return self.repos[repo_id]

    def list_files(self, repo_id: str, revision: str = "main", *, token: str | None = None) -> list[HfFileEntry]:
        files = self._check(repo_id, token)
        return [HfFileEntry(path=path, size=len(data)) for path, data in files.items()]

    def open_file(
        self, repo_id: str, revision: str, path: str, *, token: str | None = None
    ) -> tuple[io.BytesIO, int]:
        files = self._check(repo_id, token)
        if path not in files:
            raise NotFoundError(f"Missing file {path!r} in {repo_id!r}")
        data = files[path]
        return io.BytesIO(data), len(data)


def test_select_repo_files_skips_hidden_unsafe_and_redundant_weights():
    entries = [
        HfFileEntry(path=".gitattributes", size=128),
        HfFileEntry(path="../escape.bin", size=10),
        HfFileEntry(path="config.json", size=64),
        HfFileEntry(path="model.safetensors", size=1024),
        HfFileEntry(path="tf_model.h5", size=2048),
        HfFileEntry(path="flax_model.msgpack", size=2048),
        HfFileEntry(path="onnx/model.onnx", size=2048),
        HfFileEntry(path="tokenizer.json", size=256),
    ]
    selected = [e.path for e in select_repo_files(entries)]
    assert selected == ["config.json", "model.safetensors", "tokenizer.json"]


def test_redirect_handler_strips_authorization_off_huggingface_and_blocks_http():
    handler = _SafeHttpsRedirectHandler()
    req = urllib.request.Request(
        "https://huggingface.co/owner/model/resolve/main/model.safetensors",
        headers={"Authorization": "Bearer hf_super_secret", "User-Agent": "xgpu-backend/1.0"},
    )
    redirected = handler.redirect_request(
        req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/repos/abc/model.safetensors?sig=1"
    )
    assert redirected is not None
    assert "Authorization" not in redirected.headers
    assert "Authorization" not in redirected.unredirected_hdrs

    try:
        handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data/")
        raised = False
    except Exception:
        raised = True
    assert raised is True


def test_rest_huggingface_pull_sync_and_workload_consumable(api):
    fake_hf = FakeHuggingFaceClient(
        repos={
            "Qwen/Qwen2.5-0.5B-Instruct": {
                "config.json": b'{"model_type": "qwen2"}',
                "tokenizer.json": b'{"version": "1.0"}',
                "model.safetensors": b"SAFETENSORS_BYTES",
                "tf_model.h5": b"IGNORED_REDUNDANT_TF_WEIGHTS",
                ".gitattributes": b"*.safetensors filter=lfs",
            }
        }
    )
    api.client.app.state.hf_client = fake_hf
    alice = api.user("alice")
    bob = api.user("bob")

    res = api.client.post(
        "/ai/models/pull-huggingface",
        json={
            "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "revision": "main",
            "background": False,
        },
        headers=alice,
    )
    assert res.status_code == 200, res.text
    body = res.json()
    model = body["model"]
    pull = body["pull"]
    assert model["name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert pull["status"] == "SUCCEEDED"
    assert pull["files_total"] == 3
    assert pull["files_done"] == 3
    assert pull["bytes_downloaded"] == len(b'{"model_type": "qwen2"}{"version": "1.0"}SAFETENSORS_BYTES')

    keys = sorted(f["key"] for f in model["files"])
    assert keys == [
        f"{model['path']}config.json",
        f"{model['path']}model.safetensors",
        f"{model['path']}tokenizer.json",
    ]
    assert api.storage.read(f"{model['path']}model.safetensors", 1024) == b"SAFETENSORS_BYTES"

    # Pull status & per-model pull history are readable by owner, denied to other users
    pull_get = api.client.get(f"/ai/models/pulls/{pull['id']}", headers=alice)
    assert pull_get.status_code == 200 and pull_get.json()["status"] == "SUCCEEDED"
    assert api.client.get(f"/ai/models/pulls/{pull['id']}", headers=bob).status_code == 403

    pulls_list = api.client.get(f"/ai/models/{model['id']}/pulls", headers=alice)
    assert pulls_list.status_code == 200 and len(pulls_list.json()) == 1
    assert api.client.get(f"/ai/models/{model['id']}/pulls", headers=bob).status_code == 403


def test_rest_huggingface_pull_background_gated_and_validation(api):
    fake_hf = FakeHuggingFaceClient(
        repos={"meta-llama/Llama-3.2-1B": {"config.json": b"{}", "model.safetensors": b"WEIGHTS"}},
        gated={"meta-llama/Llama-3.2-1B"},
    )
    api.client.app.state.hf_client = fake_hf
    alice = api.user("alice")

    # Invalid repo_id rejected (422)
    bad = api.client.post(
        "/ai/models/pull-huggingface",
        json={"repo_id": "https://evil.local/model", "background": False},
        headers=alice,
    )
    assert bad.status_code == 422

    # Gated repo without token rejected (403)
    denied = api.client.post(
        "/ai/models/pull-huggingface",
        json={"repo_id": "meta-llama/Llama-3.2-1B", "background": False},
        headers=alice,
    )
    assert denied.status_code == 403

    # Gated repo with valid token succeeds asynchronously; token never appears in response
    ok = api.client.post(
        "/ai/models/pull-huggingface",
        json={
            "repo_id": "meta-llama/Llama-3.2-1B",
            "name": "Llama 3.2 1B Test",
            "hf_token": fake_hf.valid_token,
            "background": True,
        },
        headers=alice,
    )
    assert ok.status_code == 200, ok.text
    assert fake_hf.valid_token not in ok.text
    pull_id = ok.json()["pull"]["id"]

    deadline = time.monotonic() + 5.0
    final_pull = None
    while time.monotonic() < deadline:
        polled = api.client.get(f"/ai/models/pulls/{pull_id}", headers=alice)
        assert polled.status_code == 200
        final_pull = polled.json()
        if final_pull["status"] in ("SUCCEEDED", "FAILED"):
            break
        time.sleep(0.05)
    assert final_pull is not None and final_pull["status"] == "SUCCEEDED"
    assert final_pull["files_done"] == 2
    assert fake_hf.valid_token not in str(final_pull)


def test_mcp_core_tools_pull_and_list_huggingface_models(api):
    fake_hf = FakeHuggingFaceClient(
        repos={"sshleifer/tiny-gpt2": {"config.json": b'{"architectures": ["GPT2LMHeadModel"]}', "model.safetensors": b"TINY"}}
    )
    api.client.app.state.hf_client = fake_hf
    alice = api.user("alice")

    # tools/list exposes built-in core catalog tools for a regular user with models:read/write
    tl = api.client.post("/mcp", json={"id": 1, "method": "tools/list"}, headers=alice).json()
    tool_names = [t["name"] for t in tl["result"]["tools"]]
    assert "catalog.pull_huggingface_model" in tool_names
    assert "catalog.get_huggingface_pull" in tool_names
    assert "catalog.list_ai_models" in tool_names

    # tools/call pulls model synchronously for deterministic test
    pull_call = api.client.post(
        "/mcp",
        json={
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "catalog.pull_huggingface_model",
                "arguments": {
                    "repo_id": "sshleifer/tiny-gpt2",
                    "name": "Tiny GPT2 MCP",
                    "background": False,
                },
            },
        },
        headers=alice,
    ).json()
    assert "error" not in pull_call, pull_call
    result = pull_call["result"]
    assert result["isError"] is False
    structured = result["structuredContent"]
    assert structured["model"]["name"] == "Tiny GPT2 MCP"
    assert structured["pull"]["status"] == "SUCCEEDED"
    pull_id = structured["pull"]["id"]

    # tools/call checks pull status
    status_call = api.client.post(
        "/mcp",
        json={
            "id": 3,
            "method": "tools/call",
            "params": {"name": "catalog.get_huggingface_pull", "arguments": {"pull_id": pull_id}},
        },
        headers=alice,
    ).json()
    assert status_call["result"]["structuredContent"]["status"] == "SUCCEEDED"

    # tools/call lists AI models including the newly pulled one
    list_call = api.client.post(
        "/mcp",
        json={"id": 4, "method": "tools/call", "params": {"name": "catalog.list_ai_models", "arguments": {}}},
        headers=alice,
    ).json()
    items = list_call["result"]["structuredContent"]["items"]
    assert any(item["name"] == "Tiny GPT2 MCP" for item in items)


def test_huggingface_search_rest_and_mcp(api):
    fake_hf = FakeHuggingFaceClient(
        catalog=[
            HfModelSummary(
                repo_id="Qwen/Qwen2.5-0.5B-Instruct",
                author="Qwen",
                pipeline_tag="text-generation",
                library_name="transformers",
                downloads=1_200_000,
                likes=900,
                gated=False,
                tags=("transformers", "safetensors"),
            ),
            HfModelSummary(
                repo_id="stabilityai/sdxl-turbo",
                author="stabilityai",
                pipeline_tag="text-to-image",
                library_name="diffusers",
                downloads=850_000,
                likes=1200,
                gated=False,
                tags=("diffusers",),
            ),
            HfModelSummary(
                repo_id="org/private-qwen",
                author="org",
                pipeline_tag="text-generation",
                downloads=10,
                likes=1,
                private=True,
            ),
        ]
    )
    api.client.app.state.hf_client = fake_hf
    alice = api.user("alice")

    # REST search filters by query & task; private repo omitted without X-HF-Token
    res = api.client.get(
        "/ai/models/huggingface/search",
        params={"q": "qwen", "task": "text-generation", "limit": 10},
        headers=alice,
    )
    assert res.status_code == 200, res.text
    items = res.json()["items"]
    assert [i["repo_id"] for i in items] == ["Qwen/Qwen2.5-0.5B-Instruct"]
    assert items[0]["downloads"] == 1_200_000

    # With X-HF-Token header, private repo is included
    res_priv = api.client.get(
        "/ai/models/huggingface/search",
        params={"q": "qwen"},
        headers={**alice, "X-HF-Token": fake_hf.valid_token},
    )
    assert res_priv.status_code == 200
    assert {i["repo_id"] for i in res_priv.json()["items"]} == {"Qwen/Qwen2.5-0.5B-Instruct", "org/private-qwen"}

    # Invalid task filter rejected with 422
    bad_task = api.client.get("/ai/models/huggingface/search", params={"task": "../../bad"}, headers=alice)
    assert bad_task.status_code == 422

    # MCP catalog.search_huggingface_models works identically
    mcp_res = api.client.post(
        "/mcp",
        json={
            "id": 10,
            "method": "tools/call",
            "params": {"name": "catalog.search_huggingface_models", "arguments": {"query": "sdxl", "task": "text-to-image"}},
        },
        headers=alice,
    ).json()
    assert "error" not in mcp_res, mcp_res
    found = mcp_res["result"]["structuredContent"]["items"]
    assert [i["repo_id"] for i in found] == ["stabilityai/sdxl-turbo"]
