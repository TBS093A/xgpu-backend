# ADR-0006: Files move only through presigned URLs; the API never proxies them

**Status:** Accepted
**Date:** 2026-12-05 (decided in `263ab4c`, PR #26). Backfilled on 2026-12-15 from the code and
the history. The options below are reconstructed, because the original discussion was not
written down.

## Context

Jobs read and write large files: scenes, frames, video, datasets, model weights and checkpoints.
They are uploaded by browsers, downloaded and uploaded by nodes (some of them untrusted, behind
NAT), and listed in the UI. v1 handed out storage keys and created per-user AWS keys at
registration (`ce1e5cd`). A storage key or credential in a client's hands is access to more
than one object.

## Options

1. **Proxy files through the API.** Full control, but gigabytes pass through API replicas, which
   ties their memory, bandwidth and timeouts to file sizes.
2. **Give clients storage credentials** (per user or per node). The client then decides what it
   reads or writes, and revoking access means rotating keys.
3. **Presigned URLs only.** The API decides who may touch which object and hands out a short-lived
   URL for exactly that: GET, a PUT of one object, or a POST policy for one prefix.

## Decision

Option 3 (`263ab4c`):
- The `Storage` port offers `presign_get`, `presign_put` and `presign_post`
  (`xgpu/storage/base.py:14-25`). Its adapters are `MinioStorage` (any S3-compatible endpoint)
  and `FakeStorage` for tests.
- URLs live for `XGPU_PRESIGN_SECONDS`, 6 h by default (`xgpu/config.py:81`).
- Storage keys depend on the owner and the id, never on names, so a rename never moves files.
  Deleting a row deletes its files.

The main reason: the API stays out of the data path, and no client ever holds a credential
wider than one object or one prefix for a few hours.

## Consequences

- An API response never includes a storage key or credential (`CLAUDE.md`, rule 6).
- Long transfers can outlive their URL. The agent refreshes them through
  `POST /agent/v1/attempts/{attempt_id}/transfer-refresh` (`xgpu/agent/api.py:295`).
- Files are not scanned in transit by the API. Anything that runs on a node goes through
  artifact admission (`xgpu/admission/`), not through the upload path.
- The storage service must be reachable by browsers and nodes, so the URLs are signed for its
  public address (`MINIO_PUBLIC_URL`, `xgpu/config.py:75`).
