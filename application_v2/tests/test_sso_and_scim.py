"""SSO (OIDC), MFA and SCIM deprovisioning."""

from __future__ import annotations

from datetime import datetime, timedelta
import pytest
from xgpu.identity.sso import IdpClaims, SsoAuthError, SsoLifecycleService


def test_sso_oidc_mfa_and_scim_deprovisioning() -> None:
    class FakeIdp:
        def verify_id_token(self, raw_token: str) -> IdpClaims:
            if raw_token == "tok-no-mfa":
                return IdpClaims("sub-bob", "bob@co.io", ("ml-team",), amr_mfa_verified=False)
            return IdpClaims("sub-alice", "alice@co.io", ("ml-team",), amr_mfa_verified=True)

    sso = SsoLifecycleService(
        idp=FakeIdp(),
        group_to_project_role={"ml-team": (42, "MEMBER")},
        session_ttl_seconds=3600,
        require_mfa=True,
    )
    t0 = datetime(2026, 12, 10, 12, 0, 0)
    with pytest.raises(SsoAuthError, match="MFA"):
        sso.login_oidc("tok-no-mfa", now=t0)

    sess = sso.login_oidc("tok-alice", now=t0)
    assert sess.project_roles == {42: "MEMBER"}
    assert sso.validate_session(sess.session_id, project_id=42, now=t0 + timedelta(minutes=5)).subject == "sub-alice"

    # SCIM deprovisioning revokes existing active session immediately!
    res = sso.scim_deprovision_user("sub-alice")
    assert res["revoked_sessions"] == 1
    with pytest.raises(SsoAuthError):
        sso.validate_session(sess.session_id, project_id=42, now=t0 + timedelta(minutes=6))
