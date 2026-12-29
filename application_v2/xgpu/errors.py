"""Domain errors: what services raise when a request cannot be served (CLAUDE.md, rule 1).

Services, domain code and models never import FastAPI. They raise one of these instead, and the
API layer turns it into a response in one place (``xgpu.web.errors``), with the same body
FastAPI's ``HTTPException`` produced: ``{"detail": ...}``.

``status_code`` is the HTTP status of each kind. It lives here, as plain data, so code that
reports an error through another protocol (MCP JSON-RPC) or wraps one error in another reads it
from the same place. Choose the kind by what went wrong, not by the status you want.
"""

from __future__ import annotations

from typing import Any


class DomainError(Exception):
    """Base of the errors the API layer answers as ``{"detail": detail}`` with ``status_code``."""

    status_code = 400

    def __init__(self, detail: Any = None) -> None:
        super().__init__(detail if isinstance(detail, str) else repr(detail))
        self.detail = detail


class InvalidInputError(DomainError):
    """The request is well-formed but its values break a rule (a bad digest, a negative limit)."""

    status_code = 422


class AccessDeniedError(DomainError):
    """The caller is known but may not do this (scope, project, ownership, admission, approval)."""

    status_code = 403


class NotFoundError(DomainError):
    """The thing the request names does not exist, or the caller may not know that it does."""

    status_code = 404


class ConflictError(DomainError):
    """The current state forbids the change (already terminal, a name collision, wrong state)."""

    status_code = 409


class BudgetExceededError(DomainError):
    """The project's budget does not allow the spend."""

    status_code = 402


class StorageQuotaExceededError(DomainError):
    """Storage hard quota for the project, organization, or cluster has been exceeded."""

    status_code = 507


class UnavailableError(DomainError):
    """A dependency the request needs is degraded; retrying later may work."""

    status_code = 503
