"""Interactive GPU Workspaces: Jupyter, VS Code & SSH via Authenticated Proxy (Stage F1: X02).

Design invariants (per X02):
- Each ``WorkspaceSession`` binds an individual owner, project, persistent home volume (D04),
  and GPU allocation.
- Network exposure is strictly via an authenticated per-session proxy token — raw public
  unauthenticated port exposure is forbidden (``allow_public_port=True`` is rejected!).
- Idle timeout policy automatically stops inactive workspaces and reclaims GPUs while preserving
  the persistent home volume so reconnecting restores all user files cleanly.
"""

from __future__ import annotations

import enum
import secrets
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from xgpu.clock import utcnow


class WorkspaceKind(str, enum.Enum):
    JUPYTER = "jupyter"
    VSCODE = "vscode"
    SSH = "ssh"


class WorkspaceState(str, enum.Enum):
    RUNNING = "RUNNING"
    STOPPED_IDLE = "STOPPED_IDLE"
    TERMINATED = "TERMINATED"


@dataclass
class WorkspaceSession:
    workspace_id: str
    project_id: int
    owner_user_id: int
    kind: WorkspaceKind
    gpu_count: int
    home_volume_id: str
    proxy_path: str
    proxy_auth_token: str
    idle_timeout_seconds: int = 1800
    state: WorkspaceState = WorkspaceState.RUNNING
    last_activity_at: datetime = field(default_factory=utcnow)
    gpu_allocated: bool = True


class WorkspaceSecurityError(PermissionError):
    """Raised when an unauthenticated or unauthorized workspace proxy access is attempted."""


class WorkspaceManager:
    """Manages interactive GPU workspaces with authenticated proxy, persistent home & idle shutdown (X02)."""

    def __init__(self) -> None:
        self._sessions: dict[str, WorkspaceSession] = {}
        self._volume_files: dict[str, dict[str, str]] = {}  # home_volume_id -> persisted files

    def launch_workspace(
        self,
        *,
        project_id: int,
        owner_user_id: int,
        kind: WorkspaceKind,
        gpu_count: int = 1,
        home_volume_id: str | None = None,
        idle_timeout_seconds: int = 1800,
        expose_public_port: bool = False,
        now: datetime | None = None,
    ) -> WorkspaceSession:
        if expose_public_port:
            raise WorkspaceSecurityError(
                "Direct public port exposure is forbidden for GPU workspaces; use authenticated proxy"
            )
        wid = f"ws-{uuid.uuid4().hex[:10]}"
        vol_id = home_volume_id or f"vol-home-{owner_user_id}-{project_id}"
        self._volume_files.setdefault(vol_id, {})
        sess = WorkspaceSession(
            workspace_id=wid,
            project_id=project_id,
            owner_user_id=owner_user_id,
            kind=kind,
            gpu_count=max(0, int(gpu_count)),
            home_volume_id=vol_id,
            proxy_path=f"/workspaces/{wid}/proxy",
            proxy_auth_token=f"ws_tok_{secrets.token_urlsafe(24)}",
            idle_timeout_seconds=max(60, int(idle_timeout_seconds)),
            state=WorkspaceState.RUNNING,
            last_activity_at=now or utcnow(),
            gpu_allocated=(gpu_count > 0),
        )
        self._sessions[wid] = sess
        return sess

    def access_via_proxy(
        self,
        *,
        workspace_id: str,
        actor_user_id: int,
        proxy_token: str,
        now: datetime | None = None,
    ) -> WorkspaceSession:
        sess = self._sessions[workspace_id]
        if sess.state != WorkspaceState.RUNNING:
            raise RuntimeError(f"Workspace {workspace_id!r} is not RUNNING (state={sess.state.value})")
        if actor_user_id != sess.owner_user_id:
            raise WorkspaceSecurityError("Workspace session is restricted to its individual owner")
        if not secrets.compare_digest(proxy_token, sess.proxy_auth_token):
            raise WorkspaceSecurityError("Invalid workspace proxy authentication token")
        sess.last_activity_at = now or utcnow()
        return sess

    def save_file(self, *, workspace_id: str, path: str, content: str) -> None:
        sess = self._sessions[workspace_id]
        self._volume_files[sess.home_volume_id][path] = content

    def read_file(self, *, workspace_id: str, path: str) -> str:
        sess = self._sessions[workspace_id]
        return self._volume_files[sess.home_volume_id][path]

    def reclaim_idle(self, now: datetime) -> list[str]:
        """Stop idle workspaces and release their GPUs while preserving persistent home volumes (X02)."""
        reclaimed: list[str] = []
        for sess in self._sessions.values():
            if sess.state != WorkspaceState.RUNNING:
                continue
            if (now - sess.last_activity_at) >= timedelta(seconds=sess.idle_timeout_seconds):
                sess.state = WorkspaceState.STOPPED_IDLE
                sess.gpu_allocated = False
                reclaimed.append(sess.workspace_id)
        return reclaimed

    def reconnect(self, *, workspace_id: str, owner_user_id: int, now: datetime | None = None) -> WorkspaceSession:
        """Re-attach to a stopped workspace, re-allocating GPU with all persistent files intact."""
        sess = self._sessions[workspace_id]
        if sess.owner_user_id != owner_user_id:
            raise WorkspaceSecurityError("Only the workspace owner may reconnect")
        if sess.state == WorkspaceState.TERMINATED:
            raise RuntimeError("Cannot reconnect to terminated workspace")
        sess.state = WorkspaceState.RUNNING
        sess.gpu_allocated = sess.gpu_count > 0
        sess.last_activity_at = now or utcnow()
        return sess


def _row_to_session(row) -> WorkspaceSession:
    return WorkspaceSession(
        workspace_id=row.workspace_id,
        project_id=row.project_id,
        owner_user_id=row.owner_user_id,
        kind=WorkspaceKind(row.kind),
        gpu_count=row.gpu_count,
        home_volume_id=row.home_volume_id,
        proxy_path=row.proxy_path,
        proxy_auth_token=row.proxy_auth_token,
        idle_timeout_seconds=row.idle_timeout_seconds,
        state=WorkspaceState(row.state),
        last_activity_at=row.last_activity_at,
        gpu_allocated=row.gpu_allocated,
    )


class SqlWorkspaceManager:
    """Durable PostgreSQL-backed GPU Workspace manager preserving sessions & home volumes across restarts."""

    def launch_workspace(
        self,
        db,
        *,
        project_id: int,
        owner_user_id: int,
        kind: WorkspaceKind,
        gpu_count: int = 1,
        home_volume_id: str | None = None,
        idle_timeout_seconds: int = 1800,
        expose_public_port: bool = False,
        now: datetime | None = None,
    ) -> WorkspaceSession:
        from xgpu.workspaces.models import WorkspaceSessionRow

        if expose_public_port:
            raise WorkspaceSecurityError(
                "Direct public port exposure is forbidden for GPU workspaces; use authenticated proxy"
            )
        ts = now or utcnow()
        wid = f"ws-{uuid.uuid4().hex[:10]}"
        vol_id = home_volume_id or f"vol-home-{owner_user_id}-{project_id}"
        row = WorkspaceSessionRow(
            workspace_id=wid,
            project_id=project_id,
            owner_user_id=owner_user_id,
            kind=kind.value,
            gpu_count=max(0, int(gpu_count)),
            home_volume_id=vol_id,
            proxy_path=f"/workspaces/{wid}/proxy",
            proxy_auth_token=f"ws_tok_{secrets.token_urlsafe(24)}",
            idle_timeout_seconds=max(60, int(idle_timeout_seconds)),
            state=WorkspaceState.RUNNING.value,
            last_activity_at=ts,
            gpu_allocated=(gpu_count > 0),
            created_at=ts,
        )
        db.add(row)
        db.flush()
        return _row_to_session(row)

    def get_workspace(self, db, workspace_id: str) -> WorkspaceSession | None:
        from xgpu.workspaces.models import WorkspaceSessionRow

        row = db.get(WorkspaceSessionRow, workspace_id)
        return _row_to_session(row) if row is not None else None

    def list_workspaces(self, db, *, owner_user_id: int | None = None, project_id: int | None = None) -> list[WorkspaceSession]:
        from xgpu.workspaces.models import WorkspaceSessionRow

        q = db.query(WorkspaceSessionRow)
        if owner_user_id is not None:
            q = q.filter(WorkspaceSessionRow.owner_user_id == owner_user_id)
        if project_id is not None:
            q = q.filter(WorkspaceSessionRow.project_id == project_id)
        return [_row_to_session(r) for r in q.order_by(WorkspaceSessionRow.created_at.desc()).all()]

    def access_via_proxy(
        self,
        db,
        *,
        workspace_id: str,
        actor_user_id: int,
        proxy_token: str,
        now: datetime | None = None,
    ) -> WorkspaceSession:
        from xgpu.workspaces.models import WorkspaceSessionRow

        row = db.get(WorkspaceSessionRow, workspace_id)
        if row is None:
            raise KeyError(workspace_id)
        if row.state != WorkspaceState.RUNNING.value:
            raise RuntimeError(f"Workspace {workspace_id!r} is not RUNNING (state={row.state})")
        if actor_user_id != row.owner_user_id:
            raise WorkspaceSecurityError("Workspace session is restricted to its individual owner")
        if not secrets.compare_digest(proxy_token, row.proxy_auth_token):
            raise WorkspaceSecurityError("Invalid workspace proxy authentication token")
        row.last_activity_at = now or utcnow()
        db.flush()
        return _row_to_session(row)

    def save_file(self, db, *, workspace_id: str, owner_user_id: int, path: str, content: str) -> None:
        from xgpu.workspaces.models import WorkspaceSessionRow, WorkspaceVolumeFileRow

        row = db.get(WorkspaceSessionRow, workspace_id)
        if row is None:
            raise KeyError(workspace_id)
        if row.owner_user_id != owner_user_id:
            raise WorkspaceSecurityError("Only the workspace owner may write files")
        existing = (
            db.query(WorkspaceVolumeFileRow)
            .filter(WorkspaceVolumeFileRow.home_volume_id == row.home_volume_id, WorkspaceVolumeFileRow.path == path)
            .first()
        )
        if existing is not None:
            existing.content = content
            existing.updated_at = utcnow()
        else:
            db.add(
                WorkspaceVolumeFileRow(
                    home_volume_id=row.home_volume_id, path=path, content=content, updated_at=utcnow()
                )
            )
        db.flush()

    def read_file(self, db, *, workspace_id: str, owner_user_id: int, path: str) -> str:
        from xgpu.workspaces.models import WorkspaceSessionRow, WorkspaceVolumeFileRow

        row = db.get(WorkspaceSessionRow, workspace_id)
        if row is None:
            raise KeyError(workspace_id)
        if row.owner_user_id != owner_user_id:
            raise WorkspaceSecurityError("Only the workspace owner may read files")
        file_row = (
            db.query(WorkspaceVolumeFileRow)
            .filter(WorkspaceVolumeFileRow.home_volume_id == row.home_volume_id, WorkspaceVolumeFileRow.path == path)
            .first()
        )
        if file_row is None:
            raise KeyError(path)
        return file_row.content

    def reclaim_idle(self, db, now: datetime) -> list[str]:
        from xgpu.workspaces.models import WorkspaceSessionRow

        reclaimed: list[str] = []
        rows = db.query(WorkspaceSessionRow).filter(WorkspaceSessionRow.state == WorkspaceState.RUNNING.value).all()
        for row in rows:
            if (now - row.last_activity_at) >= timedelta(seconds=row.idle_timeout_seconds):
                row.state = WorkspaceState.STOPPED_IDLE.value
                row.gpu_allocated = False
                reclaimed.append(row.workspace_id)
        db.flush()
        return reclaimed

    def reconnect(self, db, *, workspace_id: str, owner_user_id: int, now: datetime | None = None) -> WorkspaceSession:
        from xgpu.workspaces.models import WorkspaceSessionRow

        row = db.get(WorkspaceSessionRow, workspace_id)
        if row is None:
            raise KeyError(workspace_id)
        if row.owner_user_id != owner_user_id:
            raise WorkspaceSecurityError("Only the workspace owner may reconnect")
        if row.state == WorkspaceState.TERMINATED.value:
            raise RuntimeError("Cannot reconnect to a terminated workspace")
        row.state = WorkspaceState.RUNNING.value
        row.gpu_allocated = row.gpu_count > 0
        row.last_activity_at = now or utcnow()
        db.flush()
        return _row_to_session(row)

    def terminate(self, db, *, workspace_id: str, owner_user_id: int) -> WorkspaceSession:
        from xgpu.workspaces.models import WorkspaceSessionRow

        row = db.get(WorkspaceSessionRow, workspace_id)
        if row is None:
            raise KeyError(workspace_id)
        if row.owner_user_id != owner_user_id:
            raise WorkspaceSecurityError("Only the workspace owner may terminate")
        row.state = WorkspaceState.TERMINATED.value
        row.gpu_allocated = False
        db.flush()
        return _row_to_session(row)
