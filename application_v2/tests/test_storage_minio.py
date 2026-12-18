"""Unit tests verifying MinioStorage translates S3 NoSuchKey into FileNotFoundError."""

from __future__ import annotations

import pytest
from minio.error import S3Error

from xgpu.storage.base import MinioStorage


def _s3_error(code: str) -> S3Error:
    return S3Error(code=code, message="missing", resource="/xgpu/k", request_id="req", host_id="host", response=None)


class _MissingClient:
    def __init__(self, code: str = "NoSuchKey") -> None:
        self._code = code

    def stat_object(self, bucket: str, key: str):
        raise _s3_error(self._code)

    def get_object(self, bucket: str, key: str):
        raise _s3_error(self._code)

    def copy_object(self, bucket: str, dst_key: str, source):
        raise _s3_error(self._code)


def _storage_with(client) -> MinioStorage:
    s = MinioStorage.__new__(MinioStorage)
    s._client = client
    s._bucket = "xgpu"
    return s


def test_minio_storage_translates_nosuchkey_to_file_not_found():
    storage = _storage_with(_MissingClient("NoSuchKey"))
    with pytest.raises(FileNotFoundError, match="global/state.json"):
        storage.read("global/state.json", 1024)
    with pytest.raises(FileNotFoundError, match="missing.bin"):
        storage.copy("missing.bin", "dst.bin")
    with pytest.raises(FileNotFoundError, match="missing.bin"):
        storage.sha256("missing.bin")


def test_minio_storage_propagates_non_missing_s3_errors():
    storage = _storage_with(_MissingClient("AccessDenied"))
    with pytest.raises(S3Error):
        storage.read("secret.json", 1024)


def test_folder_inputs_attaches_stable_cache_key_that_rotates_on_update():
    from xgpu.storage.base import FakeStorage
    from xgpu.workloads.inputs import folder_inputs

    storage = FakeStorage()
    storage.put("1/ai_models/2/model.safetensors", b"weights-v1")
    first = folder_inputs(storage, "1/ai_models/2/", ["model.safetensors"], "/work/in/model")
    assert len(first) == 1
    key1 = first[0].get("cache_key")
    assert isinstance(key1, str) and len(key1) == 64

    # Identical object produces identical cache_key
    again = folder_inputs(storage, "1/ai_models/2/", ["model.safetensors"], "/work/in/model")
    assert again[0]["cache_key"] == key1

    # Updated object rotates cache_key
    storage.put("1/ai_models/2/model.safetensors", b"weights-v2-longer")
    updated = folder_inputs(storage, "1/ai_models/2/", ["model.safetensors"], "/work/in/model")
    assert updated[0]["cache_key"] != key1

    # Non-cacheable (e.g. mutable checkpoints) omits cache_key
    uncached = folder_inputs(storage, "1/ai_models/2/", ["model.safetensors"], "/work/in/checkpoints", cacheable=False)
    assert "cache_key" not in uncached[0]
