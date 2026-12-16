"""Domain errors (``xgpu.errors``) as HTTP responses, registered once in ``create_app``."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from xgpu.errors import DomainError


async def domain_error_response(_request: Request, exc: DomainError) -> JSONResponse:
    # The same body FastAPI's HTTPException produces, so clients see no difference.
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, domain_error_response)
