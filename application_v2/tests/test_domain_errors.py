"""Services raise xgpu.errors, never HTTPException; the API layer answers them in one place.

The body stays the one FastAPI's HTTPException produced ({"detail": ...}), so moving a service
off HTTPException changes nothing a client sees.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from xgpu.errors import (
    AccessDeniedError,
    BudgetExceededError,
    ConflictError,
    DomainError,
    InvalidInputError,
    NotFoundError,
    UnavailableError,
)
from xgpu.web.errors import register_error_handlers


def _app_raising(exc: Exception) -> TestClient:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/boom")
    def boom():
        raise exc

    return TestClient(app)


def test_each_kind_of_domain_error_has_its_status_and_the_httpexception_body():
    cases = [
        (InvalidInputError("bad digest"), 422),
        (AccessDeniedError("no scope"), 403),
        (NotFoundError("missing"), 404),
        (ConflictError("already terminal"), 409),
        (BudgetExceededError("over budget"), 402),
        (UnavailableError("plugin degraded"), 503),
    ]
    for exc, status in cases:
        r = _app_raising(exc).get("/boom")
        assert (r.status_code, r.json()) == (status, {"detail": exc.detail}), type(exc).__name__


def test_a_structured_detail_is_returned_as_is():
    detail = {"code": "collision", "plugins": ["a", "b"]}
    r = _app_raising(ConflictError(detail)).get("/boom")
    assert r.status_code == 409
    assert r.json() == {"detail": detail}


def test_domain_errors_are_plain_exceptions_with_their_detail():
    exc = AccessDeniedError("Credential is scoped to a different project")
    assert isinstance(exc, DomainError)
    assert str(exc) == exc.detail
    assert exc.status_code == 403


def test_service_errors_keep_their_status_and_message_through_the_real_app(api):
    owner = api.user("owner")
    other = api.user("other")
    org = api.organization(owner)
    body = {"slug": "p1", "name": "P1"}

    missing = api.client.post("/organizations/999999/projects", json=body, headers=owner)
    assert (missing.status_code, missing.json()) == (404, {"detail": "Organization not found"})

    foreign = api.client.post(f"/organizations/{org['id']}/projects", json=body, headers=other)
    assert foreign.status_code == 403
    assert foreign.json() == {"detail": "Only the organization owner or an admin may do this"}
