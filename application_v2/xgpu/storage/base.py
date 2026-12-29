"""Object storage port. Files never pass through the backend: it hands out presigned URLs. The one
exception is result verification, which reads small samples (a frame) to compare them.

Keys are paths inside one bucket (``XGPU_STORAGE_BUCKET``), e.g. ``{user_id}/3d_models/...``.
The storage credentials stay on the server; clients only ever receive signed URLs.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Protocol

from xgpu.clock import utcnow


class Storage(Protocol):
    def ensure_bucket(self) -> None:
        """Create the bucket when missing (called once at startup)."""

    def presign_get(self, key: str) -> str:
        """URL to download one object."""

    def presign_put(self, key: str) -> str:
        """URL to upload exactly one object (HTTP PUT)."""

    def presign_post(self, prefix: str) -> dict:
        """Form upload policy for any object under ``prefix``: {"url": str, "fields": dict}."""

    def list(self, prefix: str) -> list[str]:
        """Keys of the objects under ``prefix``, sorted."""

    def sizes(self, prefix: str) -> dict[str, int]:
        """Size in bytes of every object under ``prefix``, by key."""

    def fingerprints(self, prefix: str) -> dict[str, str]:
        """Stable version/content fingerprint per object under ``prefix`` (for agent-local input caching)."""

    def delete_prefix(self, prefix: str) -> None:
        """Remove every object under ``prefix``."""

    def delete_keys(self, keys: list[str]) -> int:
        """Remove the given exact object keys and return how many were deleted."""

    def last_modified(self, prefix: str) -> dict[str, datetime]:
        """Last-modified UTC naive timestamp per object under ``prefix``."""

    def read(self, key: str, max_bytes: int) -> bytes:
        """Content of one small object; raises when it is missing or larger than ``max_bytes``."""

    def put_bytes(self, key: str, data: bytes) -> str | None:
        """Write a small object (e.g. manifest JSON) and return its version/etag if supported."""

    def put_stream(self, key: str, stream, length: int = -1) -> str | None:
        """Stream a potentially large object into storage without buffering it in memory."""

    def copy(self, src_key: str, dst_key: str) -> str | None:
        """Server-side copy ``src_key`` -> ``dst_key`` (for immutable publishing); returns version/etag."""

    def sha256(self, key: str) -> str:
        """SHA-256 hex digest of the stored object at ``key``."""

    def ping(self) -> None:
        """Verify storage reachability without mutating state."""

    def capacity(self) -> dict[str, int | str] | None:
        """Return total/used/free bytes of the backing storage when available, else None."""


class FakeStorage:
    """In-memory storage for tests and local runs without MinIO (URLs are not reachable)."""

    def __init__(
        self,
        base_url: str = "http://storage.invalid",
        bucket: str = "xgpu",
        *,
        capacity_bytes: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.bucket = bucket
        self.objects: set[str] = set()
        self.contents: dict[str, bytes] = {}
        self.versions: dict[str, int] = {}
        self.modified_at: dict[str, datetime] = {}
        self._capacity_bytes = capacity_bytes

    def ensure_bucket(self) -> None:
        pass

    def put(self, key: str, data: bytes = b"", *, modified_at: datetime | None = None) -> None:
        """Simulate a client upload."""
        self.objects.add(key)
        self.contents[key] = data
        self.versions[key] = self.versions.get(key, 0) + 1
        self.modified_at[key] = modified_at or utcnow()

    def put_bytes(self, key: str, data: bytes) -> str | None:
        self.put(key, data)
        return f"v{self.versions[key]}"

    def put_stream(self, key: str, stream, length: int = -1) -> str | None:
        return self.put_bytes(key, stream.read())

    def copy(self, src_key: str, dst_key: str) -> str | None:
        if src_key not in self.objects:
            raise FileNotFoundError(src_key)
        return self.put_bytes(dst_key, self.contents.get(src_key, b""))

    def sha256(self, key: str) -> str:
        import hashlib

        if key not in self.objects:
            raise FileNotFoundError(key)
        return hashlib.sha256(self.contents.get(key, b"")).hexdigest()

    def read(self, key: str, max_bytes: int) -> bytes:
        if key not in self.objects:
            raise FileNotFoundError(key)
        data = self.contents.get(key, b"")
        if len(data) > max_bytes:
            raise ValueError(f"{key} is larger than {max_bytes} bytes")
        return data

    def presign_get(self, key: str) -> str:
        return f"{self.base_url}/{self.bucket}/{key}?signature=fake"

    def presign_put(self, key: str) -> str:
        return f"{self.base_url}/{self.bucket}/{key}?signature=fake&method=PUT"

    def presign_post(self, prefix: str) -> dict:
        return {"url": f"{self.base_url}/{self.bucket}", "fields": {"key": prefix + "${filename}", "policy": "fake"}}

    def list(self, prefix: str) -> list[str]:
        return sorted(key for key in self.objects if key.startswith(prefix))

    def sizes(self, prefix: str) -> dict[str, int]:
        return {key: len(self.contents.get(key, b"")) for key in self.list(prefix)}

    def fingerprints(self, prefix: str) -> dict[str, str]:
        return {key: f"v{self.versions.get(key, 0)}:{len(self.contents.get(key, b''))}:{self.sha256(key)}" for key in self.list(prefix)}

    def delete_prefix(self, prefix: str) -> None:
        for key in list(self.objects):
            if key.startswith(prefix):
                self.objects.discard(key)
                self.contents.pop(key, None)
                self.modified_at.pop(key, None)

    def delete_keys(self, keys: list[str]) -> int:
        removed = 0
        for key in keys:
            if key in self.objects:
                self.objects.discard(key)
                self.contents.pop(key, None)
                self.modified_at.pop(key, None)
                removed += 1
        return removed

    def last_modified(self, prefix: str) -> dict[str, datetime]:
        return {key: self.modified_at.get(key, utcnow()) for key in self.list(prefix)}

    def ping(self) -> None:
        return None

    def capacity(self) -> dict[str, int | str] | None:
        if self._capacity_bytes is None:
            return None
        used = sum(len(data) for data in self.contents.values())
        free = max(0, self._capacity_bytes - used)
        return {"total_bytes": self._capacity_bytes, "used_bytes": used, "free_bytes": free, "source": "configured"}


class MinioStorage:
    """``endpoint`` is where the backend talks to storage; ``public_endpoint`` (default: the same)
    is the address signed into URLs for browsers and nodes. Signing is offline (fixed region), so
    the backend never needs to reach the public address itself."""

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        secure: bool,
        expires_seconds: int,
        *,
        public_endpoint: str | None = None,
        public_secure: bool | None = None,
        region: str = "us-east-1",
        capacity_bytes: int | None = None,
    ) -> None:
        from minio import Minio

        public_secure = secure if public_secure is None else public_secure
        self._endpoint = endpoint
        self._access_key = access_key
        self._secret_key = secret_key
        self._secure = secure
        self._capacity_bytes = capacity_bytes
        self._cap_cache: tuple[float, dict[str, int | str] | None] | None = None
        self._client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure, region=region)
        self._signer = Minio(
            public_endpoint or endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=public_secure,
            region=region,
        )
        self._bucket = bucket
        self._public_base = f"{'https' if public_secure else 'http'}://{public_endpoint or endpoint}"
        self._expires = timedelta(seconds=expires_seconds)

    def ensure_bucket(self) -> None:
        if not self._client.bucket_exists(self._bucket):
            self._client.make_bucket(self._bucket)

    def presign_get(self, key: str) -> str:
        return self._signer.presigned_get_object(self._bucket, key, expires=self._expires)

    def presign_put(self, key: str) -> str:
        return self._signer.presigned_put_object(self._bucket, key, expires=self._expires)

    def presign_post(self, prefix: str) -> dict:
        from minio.datatypes import PostPolicy

        policy = PostPolicy(self._bucket, utcnow() + self._expires)
        policy.add_starts_with_condition("key", prefix)
        fields = self._signer.presigned_post_policy(policy)
        return {"url": f"{self._public_base}/{self._bucket}", "fields": fields}

    def list(self, prefix: str) -> list[str]:
        return sorted(obj.object_name for obj in self._client.list_objects(self._bucket, prefix=prefix, recursive=True))

    def sizes(self, prefix: str) -> dict[str, int]:
        objects = self._client.list_objects(self._bucket, prefix=prefix, recursive=True)
        return {obj.object_name: obj.size for obj in objects}

    def fingerprints(self, prefix: str) -> dict[str, str]:
        objects = self._client.list_objects(self._bucket, prefix=prefix, recursive=True)
        return {obj.object_name: f"{obj.etag or ''}:{obj.size or 0}" for obj in objects}

    @staticmethod
    def _raise_if_missing(key: str, exc: Exception) -> None:
        if getattr(exc, "code", None) in {"NoSuchKey", "NoSuchObject", "NoSuchBucket", "NotFound"}:
            raise FileNotFoundError(key) from exc
        raise exc

    def read(self, key: str, max_bytes: int) -> bytes:
        from minio.error import S3Error

        try:
            size = self._client.stat_object(self._bucket, key).size
        except S3Error as exc:
            self._raise_if_missing(key, exc)
        if size > max_bytes:
            raise ValueError(f"{key} is larger than {max_bytes} bytes")
        try:
            response = self._client.get_object(self._bucket, key)
        except S3Error as exc:
            self._raise_if_missing(key, exc)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def put_bytes(self, key: str, data: bytes) -> str | None:
        import io

        result = self._client.put_object(self._bucket, key, io.BytesIO(data), length=len(data))
        return getattr(result, "version_id", None) or getattr(result, "etag", None)

    def put_stream(self, key: str, stream, length: int = -1) -> str | None:
        part_size = 10 * 1024 * 1024  # 10 MiB multipart streaming for multi-GB model weights
        kwargs = {"length": length} if length >= 0 else {"length": -1, "part_size": part_size}
        if length > part_size:
            kwargs["part_size"] = part_size
        result = self._client.put_object(self._bucket, key, stream, **kwargs)
        return getattr(result, "version_id", None) or getattr(result, "etag", None)

    def copy(self, src_key: str, dst_key: str) -> str | None:
        from minio.commonconfig import CopySource
        from minio.error import S3Error

        try:
            result = self._client.copy_object(self._bucket, dst_key, CopySource(self._bucket, src_key))
        except S3Error as exc:
            self._raise_if_missing(src_key, exc)
        return getattr(result, "version_id", None) or getattr(result, "etag", None)

    def sha256(self, key: str) -> str:
        import hashlib

        from minio.error import S3Error

        digest = hashlib.sha256()
        try:
            response = self._client.get_object(self._bucket, key)
        except S3Error as exc:
            self._raise_if_missing(key, exc)
        try:
            for chunk in response.stream(65_536):
                digest.update(chunk)
        finally:
            response.close()
            response.release_conn()
        return digest.hexdigest()

    def delete_prefix(self, prefix: str) -> None:
        from minio.deleteobjects import DeleteObject

        errors = self._client.remove_objects(self._bucket, [DeleteObject(key) for key in self.list(prefix)])
        for error in errors:  # remove_objects is lazy: iterating performs the deletion
            raise RuntimeError(f"Could not delete {error.name}: {error.message}")

    def delete_keys(self, keys: list[str]) -> int:
        from minio.deleteobjects import DeleteObject

        unique = list(dict.fromkeys(k for k in keys if k))
        if not unique:
            return 0
        removed = 0
        for i in range(0, len(unique), 500):
            batch = unique[i : i + 500]
            errors = list(self._client.remove_objects(self._bucket, [DeleteObject(key) for key in batch]))
            if errors:
                err = errors[0]
                raise RuntimeError(f"Could not delete {err.name}: {err.message}")
            removed += len(batch)
        return removed

    def last_modified(self, prefix: str) -> dict[str, datetime]:
        objects = self._client.list_objects(self._bucket, prefix=prefix, recursive=True)
        out: dict[str, datetime] = {}
        for obj in objects:
            ts = getattr(obj, "last_modified", None)
            if ts is None:
                continue
            if ts.tzinfo is not None:
                ts = ts.astimezone(timezone.utc).replace(tzinfo=None)
            out[obj.object_name] = ts
        return out

    def ping(self) -> None:
        if not self._client.bucket_exists(self._bucket):
            raise RuntimeError(f"Storage bucket {self._bucket!r} does not exist")

    def capacity(self) -> dict[str, int | str] | None:
        import time

        now = time.monotonic()
        if self._cap_cache is not None and now - self._cap_cache[0] < 30.0:
            return self._cap_cache[1]
        result = self._query_minio_capacity()
        if result is None and self._capacity_bytes is not None:
            used = sum(self.sizes("").values())
            result = {
                "total_bytes": self._capacity_bytes,
                "used_bytes": used,
                "free_bytes": max(0, self._capacity_bytes - used),
                "source": "configured",
            }
        self._cap_cache = (now, result)
        return result

    def _query_minio_capacity(self) -> dict[str, int | str] | None:
        import json

        try:
            from minio import MinioAdmin
            from minio.credentials import StaticProvider

            admin = MinioAdmin(
                self._endpoint,
                StaticProvider(self._access_key, self._secret_key),
                secure=self._secure,
            )
            info = json.loads(admin.info())
            drives = [d for srv in info.get("servers", []) for d in srv.get("drives", []) if d.get("state") == "ok"]
            if not drives:
                return None
            total = sum(int(d.get("totalspace") or 0) for d in drives)
            used = sum(int(d.get("usedspace") or 0) for d in drives)
            free = sum(int(d.get("availspace") or 0) for d in drives)
            if total <= 0:
                return None
            return {"total_bytes": total, "used_bytes": used, "free_bytes": free, "source": "minio"}
        except Exception:
            return None


def build_storage(settings) -> Storage:
    if settings.storage_backend == "fake" or not settings.minio_url:
        return FakeStorage(bucket=settings.storage_bucket, capacity_bytes=settings.storage_capacity_bytes)
    if settings.storage_backend == "minio":
        return MinioStorage(
            settings.minio_url,
            settings.minio_admin_access_key or "",
            settings.minio_admin_secret_key or "",
            settings.storage_bucket,
            settings.minio_secure,
            settings.presign_seconds,
            public_endpoint=settings.minio_public_url,
            public_secure=settings.minio_public_secure,
            region=settings.minio_region,
            capacity_bytes=settings.storage_capacity_bytes,
        )
    raise ValueError(f"Unknown XGPU_STORAGE_BACKEND: {settings.storage_backend}")
