"""Hugging Face Hub model importer (hexagonal port + HTTP adapter + streaming service).

Downloads a Hugging Face model snapshot directly into object storage under an ``AiModel`` prefix
so any offline GPU workload (``lora-finetune``, ``batch-inference``, ``image-generation``,
``inference-server``) can immediately consume it without nodes needing internet access.

Security & production invariants:
- Fixed upstream origin (``https://huggingface.co``) — no user-supplied URLs / SSRF surface.
- Optional ``hf_token`` is kept in memory for the HTTP request only — never logged or persisted.
- Every relative path segment is validated against ``workloads.inputs._SAFE_SEGMENT``.
- Files stream directly into ``Storage.put_stream`` in multipart chunks without buffering in RAM.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import BinaryIO, Protocol

from sqlalchemy.orm import Session

from xgpu.auth.principal import Principal
from xgpu.authz.policy import AI_MODELS, can_read
from xgpu.catalog.models import AiModel, AiModelPull
from xgpu.catalog.taxonomy import resolve_model_taxonomy
from xgpu.db import SessionLocal
from xgpu.errors import AccessDeniedError, InvalidInputError, NotFoundError, UnavailableError
from xgpu.storage.base import Storage
from xgpu.tenancy.service import require_project_access
from xgpu.workloads.inputs import MAX_FOLDER_FILES, _SAFE_SEGMENT

logger = logging.getLogger(__name__)

HF_BASE_URL = "https://huggingface.co"
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_PIPELINE_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
# Skip redundant non-PyTorch weight formats when safetensors weights are present unless explicitly requested.
_REDUNDANT_WEIGHT_PATTERNS = (
    "*.h5",
    "*.msgpack",
    "*.ot",
    "*.onnx",
    "*.onnx_data",
    "flax_model*",
    "tf_model*",
    "rust_model*",
)
MAX_SINGLE_FILE_BYTES = 20 * 1024 * 1024 * 1024  # 20 GiB safety ceiling per shard


@dataclass(frozen=True)
class HfFileEntry:
    path: str
    size: int


@dataclass(frozen=True)
class HfModelSummary:
    repo_id: str
    author: str | None = None
    pipeline_tag: str | None = None
    library_name: str | None = None
    downloads: int = 0
    likes: int = 0
    gated: bool = False
    private: bool = False
    tags: tuple[str, ...] = ()
    last_modified: str | None = None


class HuggingFaceClient(Protocol):
    def search_models(
        self,
        query: str = "",
        *,
        task: str | None = None,
        limit: int = 12,
        token: str | None = None,
    ) -> list[HfModelSummary]:
        """Search models on Hugging Face Hub ordered by downloads."""

    def list_files(self, repo_id: str, revision: str = "main", *, token: str | None = None) -> list[HfFileEntry]:
        """List files in ``repo_id`` at ``revision``."""

    def open_file(
        self, repo_id: str, revision: str, path: str, *, token: str | None = None
    ) -> tuple[BinaryIO, int]:
        """Open a binary stream for ``path`` and return ``(stream, content_length_or_minus_one)``."""


class _SafeHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow only HTTPS redirects and strip ``Authorization`` when leaving ``huggingface.co``."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https":
            raise urllib.error.HTTPError(newurl, code, "Refusing non-HTTPS redirect from Hugging Face", headers, fp)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and (parsed.hostname or "").lower() != "huggingface.co":
            redirected.headers.pop("Authorization", None)
            redirected.unredirected_hdrs.pop("Authorization", None)
        return redirected


class HttpHuggingFaceClient:
    """Stdlib HTTPS adapter pinned strictly to ``https://huggingface.co``."""

    def __init__(self, *, timeout_seconds: float = 60.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._opener = urllib.request.build_opener(_SafeHttpsRedirectHandler())

    @staticmethod
    def _headers(token: str | None) -> dict[str, str]:
        headers = {"User-Agent": "xgpu-backend/1.0"}
        if token and token.strip():
            headers["Authorization"] = f"Bearer {token.strip()}"
        return headers

    def search_models(
        self,
        query: str = "",
        *,
        task: str | None = None,
        limit: int = 12,
        token: str | None = None,
    ) -> list[HfModelSummary]:
        params: dict[str, str] = {
            "sort": "downloads",
            "direction": "-1",
            "limit": str(limit),
        }
        if query.strip():
            params["search"] = query.strip()
        if task:
            params["pipeline_tag"] = task
        url = f"{HF_BASE_URL}/api/models?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers=self._headers(token), method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout_seconds) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise AccessDeniedError("Hugging Face rejected the provided hf_token during search") from None
            raise UnavailableError(f"Hugging Face search API returned HTTP {exc.code}") from None
        except Exception as exc:
            raise UnavailableError(f"Could not reach Hugging Face Hub search API: {exc}") from None

        summaries: list[HfModelSummary] = []
        for item in rows if isinstance(rows, list) else []:
            if not isinstance(item, dict):
                continue
            repo_id = str(item.get("id") or item.get("modelId") or "").strip()
            if not repo_id:
                continue
            raw_tags = item.get("tags")
            tags = tuple(str(t) for t in raw_tags[:12] if isinstance(t, str)) if isinstance(raw_tags, list) else ()
            author = item.get("author") or (repo_id.split("/", 1)[0] if "/" in repo_id else None)
            summaries.append(
                HfModelSummary(
                    repo_id=repo_id,
                    author=str(author) if author else None,
                    pipeline_tag=str(item["pipeline_tag"]) if item.get("pipeline_tag") else None,
                    library_name=str(item["library_name"]) if item.get("library_name") else None,
                    downloads=int(item.get("downloads") or 0),
                    likes=int(item.get("likes") or 0),
                    gated=bool(item.get("gated")),
                    private=bool(item.get("private")),
                    tags=tags,
                    last_modified=str(item["lastModified"]) if item.get("lastModified") else None,
                )
            )
        return summaries

    def list_files(self, repo_id: str, revision: str = "main", *, token: str | None = None) -> list[HfFileEntry]:
        quoted_repo = urllib.parse.quote(repo_id, safe="/")
        quoted_rev = urllib.parse.quote(revision, safe="")
        url = f"{HF_BASE_URL}/api/models/{quoted_repo}/tree/{quoted_rev}?recursive=true"
        req = urllib.request.Request(url, headers=self._headers(token), method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout_seconds) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NotFoundError(f"Hugging Face repository {repo_id!r} (revision {revision!r}) not found") from None
            if exc.code in (401, 403):
                raise AccessDeniedError(
                    f"Hugging Face denied access to {repo_id!r}; provide a valid hf_token for gated/private models"
                ) from None
            raise UnavailableError(f"Hugging Face API returned HTTP {exc.code} for {repo_id!r}") from None
        except Exception as exc:
            raise UnavailableError(f"Could not reach Hugging Face Hub for {repo_id!r}: {exc}") from None

        entries: list[HfFileEntry] = []
        for item in rows if isinstance(rows, list) else []:
            if not isinstance(item, dict) or item.get("type") != "file":
                continue
            path = str(item.get("path") or "").lstrip("/")
            if not path:
                continue
            entries.append(HfFileEntry(path=path, size=int(item.get("size") or 0)))
        return entries

    def open_file(
        self, repo_id: str, revision: str, path: str, *, token: str | None = None
    ) -> tuple[BinaryIO, int]:
        quoted_repo = urllib.parse.quote(repo_id, safe="/")
        quoted_rev = urllib.parse.quote(revision, safe="")
        quoted_path = urllib.parse.quote(path, safe="/")
        url = f"{HF_BASE_URL}/{quoted_repo}/resolve/{quoted_rev}/{quoted_path}"
        req = urllib.request.Request(url, headers=self._headers(token), method="GET")
        resp = self._opener.open(req, timeout=self.timeout_seconds)
        raw_len = resp.headers.get("Content-Length")
        length = int(raw_len) if raw_len and raw_len.isdigit() else -1
        return resp, length


def validate_repo_id(repo_id: str) -> str:
    cleaned = repo_id.strip()
    if not _REPO_ID_RE.match(cleaned) or ".." in cleaned:
        raise InvalidInputError("Invalid Hugging Face repo_id (expected 'owner/model' or 'model')")
    return cleaned


def validate_revision(revision: str) -> str:
    cleaned = revision.strip() or "main"
    if not _REVISION_RE.match(cleaned) or ".." in cleaned.split("/"):
        raise InvalidInputError("Invalid Hugging Face revision")
    return cleaned


def search_huggingface_models(
    hf_client: HuggingFaceClient | None = None,
    *,
    query: str = "",
    task: str | None = None,
    limit: int = 12,
    hf_token: str | None = None,
) -> list[HfModelSummary]:
    """Validate search parameters and query Hugging Face Hub for matching models."""
    cleaned_query = (query or "").strip()[:120]
    cleaned_task = (task or "").strip().lower() or None
    if cleaned_task is not None and not _PIPELINE_TAG_RE.match(cleaned_task):
        raise InvalidInputError("Invalid Hugging Face pipeline task filter")
    bounded_limit = max(1, min(int(limit), 30))
    client = hf_client or HttpHuggingFaceClient()
    return client.search_models(cleaned_query, task=cleaned_task, limit=bounded_limit, token=hf_token)


def _is_safe_path(rel_path: str) -> bool:
    segments = rel_path.split("/")
    if not segments or any(seg.startswith(".") for seg in segments):
        return False
    return all(_SAFE_SEGMENT.match(seg) for seg in segments)


def _matches_any(path: str, patterns: list[str] | tuple[str, ...]) -> bool:
    low_path = path.lower()
    low_base = low_path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(low_path, pat.lower()) or fnmatch.fnmatch(low_base, pat.lower()) for pat in patterns)


def select_repo_files(
    entries: list[HfFileEntry],
    *,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
) -> list[HfFileEntry]:
    """Filter repo files to safe, bounded paths suitable for ``AiModelWorkload`` consumption."""
    safe = [e for e in entries if _is_safe_path(e.path)]
    has_safetensors = any(e.path.endswith(".safetensors") for e in safe)
    effective_ignore = list(ignore_patterns or [])
    if not allow_patterns and has_safetensors:
        effective_ignore.extend(_REDUNDANT_WEIGHT_PATTERNS)

    selected: list[HfFileEntry] = []
    for entry in sorted(safe, key=lambda e: e.path):
        if allow_patterns and not _matches_any(entry.path, allow_patterns):
            continue
        if effective_ignore and _matches_any(entry.path, effective_ignore):
            continue
        if entry.size > MAX_SINGLE_FILE_BYTES:
            raise InvalidInputError(f"File {entry.path!r} exceeds {MAX_SINGLE_FILE_BYTES} bytes limit")
        selected.append(entry)

    if not selected:
        raise InvalidInputError("No downloadable model files matched the repository filters")
    if len(selected) > MAX_FOLDER_FILES:
        raise InvalidInputError(f"Repository has {len(selected)} matching files; at most {MAX_FOLDER_FILES} are allowed")
    return selected


class _CountingStream:
    """Wraps a readable binary stream to count bytes streamed without extra buffering."""

    def __init__(self, inner: BinaryIO) -> None:
        self._inner = inner
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._inner.read(size)
        if chunk:
            self.count += len(chunk)
        return chunk


def _stream_files_into_storage(
    db: Session,
    storage: Storage,
    hf_client: HuggingFaceClient,
    pull: AiModelPull,
    prefix: str,
    files: list[HfFileEntry],
    *,
    token: str | None,
) -> None:
    pull.status = "RUNNING"
    db.commit()
    try:
        for entry in files:
            stream, content_len = hf_client.open_file(pull.repo_id, pull.revision, entry.path, token=token)
            counter = _CountingStream(stream)
            try:
                expected_len = content_len if content_len >= 0 else (entry.size if entry.size > 0 else -1)
                storage.put_stream(prefix + entry.path, counter, length=expected_len)
            finally:
                stream.close()
            pull.files_done += 1
            pull.bytes_downloaded += counter.count
            db.commit()
        pull.status = "SUCCEEDED"
        pull.finished_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        logger.warning("Hugging Face pull %s (%s) failed: %s", pull.id, pull.repo_id, exc)
        pull.status = "FAILED"
        pull.error = str(exc)[:2000]
        pull.finished_at = datetime.now(timezone.utc)
        db.commit()


def _run_background_pull(
    pull_id: str,
    prefix: str,
    files: list[HfFileEntry],
    storage: Storage,
    hf_client: HuggingFaceClient,
    token: str | None,
) -> None:
    with SessionLocal() as db:
        pull = db.get(AiModelPull, pull_id)
        if pull is None:
            return
        _stream_files_into_storage(db, storage, hf_client, pull, prefix, files, token=token)


def start_huggingface_pull(
    db: Session,
    principal: Principal,
    storage: Storage,
    *,
    repo_id: str,
    name: str | None = None,
    revision: str = "main",
    is_public: bool = False,
    project_id: int | None = None,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    hf_token: str | None = None,
    background: bool = True,
    hf_client: HuggingFaceClient | None = None,
    architecture: str | None = None,
    task: str | None = None,
    tags: list[str] | None = None,
) -> tuple[AiModel, AiModelPull]:
    """Validate, register an ``AiModel`` + ``AiModelPull``, and stream files from Hugging Face Hub."""
    if principal.user_id is None:
        raise AccessDeniedError("Service account has no backing user owner")
    cleaned_repo = validate_repo_id(repo_id)
    cleaned_rev = validate_revision(revision)
    target_project_id = project_id if project_id is not None else principal.project_id
    require_project_access(db, principal, target_project_id, write=True)

    client = hf_client or HttpHuggingFaceClient()
    entries = client.list_files(cleaned_repo, cleaned_rev, token=hf_token)
    selected = select_repo_files(entries, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns)

    resolved_name = (name or cleaned_repo).strip()
    try:
        resolved_arch, resolved_task = resolve_model_taxonomy(
            name=resolved_name,
            architecture=architecture,
            task=task,
            repo_id=cleaned_repo,
            tags=tags,
        )
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from exc

    model = AiModel(
        user_id=principal.user_id,
        project_id=target_project_id,
        name=resolved_name,
        is_public=bool(is_public),
        architecture=resolved_arch,
        task=resolved_task,
        tags=tags,
    )
    db.add(model)
    db.flush()
    model.assign_path()

    pull = AiModelPull(
        id=str(uuid.uuid4()),
        model_id=model.id,
        user_id=principal.user_id,
        repo_id=cleaned_repo,
        revision=cleaned_rev,
        status="PENDING",
        files_total=len(selected),
        files_done=0,
        bytes_downloaded=0,
    )
    db.add(pull)
    db.commit()
    db.refresh(model)
    db.refresh(pull)

    if background:
        worker = threading.Thread(
            target=_run_background_pull,
            args=(pull.id, model.storage_prefix, selected, storage, client, hf_token),
            daemon=True,
            name=f"hf-pull-{pull.id[:8]}",
        )
        worker.start()
        return model, pull

    _stream_files_into_storage(db, storage, client, pull, model.storage_prefix, selected, token=hf_token)
    db.refresh(pull)
    return model, pull


def get_huggingface_pull(db: Session, principal: Principal, pull_id: str) -> AiModelPull:
    pull = db.get(AiModelPull, pull_id)
    if pull is None:
        raise NotFoundError("Hugging Face pull not found")
    model = db.get(AiModel, pull.model_id)
    if model is None or not can_read(db, principal, model, AI_MODELS):
        raise AccessDeniedError("Not enough permissions for this AI model pull")
    return pull


def list_model_pulls(db: Session, principal: Principal, model_id: int) -> list[AiModelPull]:
    model = db.get(AiModel, model_id)
    if model is None:
        raise NotFoundError("AI model not found")
    if not can_read(db, principal, model, AI_MODELS):
        raise AccessDeniedError("Not enough permissions for this AI model")
    return (
        db.query(AiModelPull)
        .filter(AiModelPull.model_id == model_id)
        .order_by(AiModelPull.created_at.desc())
        .limit(20)
        .all()
    )
