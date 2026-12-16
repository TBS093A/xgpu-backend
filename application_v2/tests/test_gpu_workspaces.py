"""Interactive GPU workspaces: proxy security, persistence and idle reclaim."""

from __future__ import annotations

from datetime import datetime, timedelta
import pytest
from xgpu.workspaces.service import WorkspaceKind, WorkspaceManager, WorkspaceSecurityError, WorkspaceState


def test_workspace_proxy_security_persistence_and_idle_reclaim() -> None:
    wm = WorkspaceManager()
    t0 = datetime(2026, 12, 10, 12, 0, 0)

    # Public unauthenticated port exposure is forbidden!
    with pytest.raises(WorkspaceSecurityError):
        wm.launch_workspace(
            project_id=1, owner_user_id=7, kind=WorkspaceKind.JUPYTER, expose_public_port=True, now=t0
        )

    ws = wm.launch_workspace(
        project_id=1, owner_user_id=7, kind=WorkspaceKind.VSCODE, gpu_count=1, idle_timeout_seconds=600, now=t0
    )
    # Wrong user or wrong token denied
    with pytest.raises(WorkspaceSecurityError):
        wm.access_via_proxy(workspace_id=ws.workspace_id, actor_user_id=99, proxy_token=ws.proxy_auth_token)
    with pytest.raises(WorkspaceSecurityError):
        wm.access_via_proxy(workspace_id=ws.workspace_id, actor_user_id=7, proxy_token="wrong-token")

    # Owner accesses via proxy and saves notebook to persistent home volume
    wm.access_via_proxy(workspace_id=ws.workspace_id, actor_user_id=7, proxy_token=ws.proxy_auth_token, now=t0)
    wm.save_file(workspace_id=ws.workspace_id, path="train.ipynb", content="print('hello gpu')")

    # Idle policy reclaims GPU after 600s inactivity
    reclaimed = wm.reclaim_idle(t0 + timedelta(seconds=650))
    assert reclaimed == [ws.workspace_id]
    assert ws.state == WorkspaceState.STOPPED_IDLE and ws.gpu_allocated is False

    # Reconnect restores GPU allocation and preserves all files on home volume!
    wm.reconnect(workspace_id=ws.workspace_id, owner_user_id=7, now=t0 + timedelta(seconds=700))
    assert ws.state == WorkspaceState.RUNNING and ws.gpu_allocated is True
    assert wm.read_file(workspace_id=ws.workspace_id, path="train.ipynb") == "print('hello gpu')"
