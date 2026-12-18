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
