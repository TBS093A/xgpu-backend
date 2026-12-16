"""``/metrics`` (Prometheus) and the three health probes (docs/architecture/readiness-and-degradation.md).

The metrics themselves live in ``xgpu.observability``, where the services that update them import
them without pulling in FastAPI.
"""

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter(tags=["observability"])


@router.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/health/live")
async def health_live(request: Request) -> JSONResponse:
    report = await request.app.state.health.liveness()
    return JSONResponse(status_code=report.http_status, content=report.to_dict())


@router.get("/health/startup")
async def health_startup(request: Request) -> JSONResponse:
    report = await request.app.state.health.startup()
    return JSONResponse(status_code=report.http_status, content=report.to_dict())


@router.get("/health/ready")
async def health_ready(request: Request) -> JSONResponse:
    report = await request.app.state.health.readiness()
    return JSONResponse(status_code=report.http_status, content=report.to_dict())
