"""Application factory: wiring of modules, adapters and background loops."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import iter_route_contexts

from xgpu import workloads  # noqa: F401  (registers built-in workload types)
from xgpu.config import Settings, get_settings
from xgpu.db import SessionLocal, get_engine, import_all_models, unit_of_work
from xgpu.events.bus import EventBus, build_bus
from xgpu.events.outbox import relay_outbox
from xgpu.health import (
    DatabaseCheck,
    EventBusCheck,
    HealthPort,
    HealthService,
    LoopTracker,
    ReconcilerLoopsCheck,
    StorageCheck,
)
from xgpu.identity.service import cleanup_expired_tokens, setup_super_admin
from xgpu.observability import (
    background_errors,
    outbox_published,
    scheduler_assigned,
    scheduler_lost,
    scheduler_passes,
)
from xgpu.admission.images import ImageAdmissionMode
from xgpu.plugins.contract import CORE_API_VERSION
from xgpu.security.keys import validate_production_keys
from xgpu.storage.base import FakeStorage, Storage, build_storage
from xgpu.web.errors import register_error_handlers

logger = logging.getLogger("xgpu")

APP_DIR = Path(__file__).resolve().parent.parent

# The committed HTTP contract: tests/test_openapi_snapshot.py keeps it equal to the app, and the
# frontend's CI checks its API calls against it.
OPENAPI_SNAPSHOT = APP_DIR / "openapi.json"


def run_migrations() -> None:
    from alembic import command
    from alembic.config import Config

    config = Config(str(APP_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(APP_DIR / "migrations"))
    command.upgrade(config, "head")


def _scheduler_pass(storage: Storage, telemetry_store=None) -> None:
    from xgpu.scheduling.reconciler import run_once

    report = run_once(storage, telemetry_store=telemetry_store)
    if report.ran:
        scheduler_passes.inc()
        scheduler_assigned.inc(report.assigned)
        scheduler_lost.inc(report.lost)


def _token_cleanup() -> None:
    db = SessionLocal()
    try:
        cleanup_expired_tokens(db)
    finally:
        db.close()


def _storage_retention(storage: Storage) -> None:
    from xgpu.catalog.storage_stats import run_auto_retention_pass

    db = SessionLocal()
    try:
        run_auto_retention_pass(db, storage)
    finally:
        db.close()


async def _ensure_bucket(storage: Storage, tries: int = 60, delay: float = 2.0) -> None:
    for attempt in range(1, tries + 1):
        try:
            await asyncio.to_thread(storage.ensure_bucket)
            return
        except Exception as exc:
            if attempt == tries:
                logger.exception("Could not ensure the storage bucket exists; create it by hand")
                return
            if attempt == 1:
                logger.warning("Storage not reachable yet (%s); retrying", exc)
            await asyncio.sleep(delay)


def _build_routes(app: FastAPI) -> None:
    """Build every route's dependencies and validators now, during startup.

    FastAPI builds them lazily, on the first request, for all routes at once (~0.7-2 s for ~200
    routes). Without this, the first request after a deploy, often the liveness probe with its 1 s
    timeout, would pay that cost. Uvicorn accepts no request before the lifespan startup ends.
    """
    for _ in iter_route_contexts(app.router.routes):
        pass


async def _loop(name: str, interval: float, fn: Callable[[], object], tracker: LoopTracker | None = None) -> None:
    if tracker is not None:
        tracker.register(name, interval)
    while True:
        try:
            await asyncio.to_thread(fn)
            if tracker is not None:
                tracker.record_success(name)
        except Exception as exc:
            background_errors.labels(loop=name).inc()
            if tracker is not None:
                tracker.record_error(name, f"{type(exc).__name__}: {exc}")
            logger.exception("Background loop %s failed", name)
        await asyncio.sleep(interval)


def wire_state(
    app: FastAPI,
    settings: Settings,
    bus: EventBus | None = None,
    storage: Storage | None = None,
    health: HealthPort | None = None,
) -> None:
    """Give the app a fresh `app.state`: its adapters, stores, loop tracker and health service.

    `create_app` calls this once. The test suite builds the app once per session (building ~200
    routes is most of a test's setup) and calls this before each test, so no test sees another's
    adapters or state.
    """
    from fastapi.datastructures import State

    from xgpu.secrets.store import build_secret_store
    from xgpu.security.policy_broker import ToolPolicyBroker
    from xgpu.security.sandbox import ExecutorSupervisor
    from xgpu.telemetry.sql_store import build_telemetry_store

    state = app.state = State()
    state.settings = settings
    state.startup_done = False
    state.bus = bus or build_bus(settings.event_bus_backend, settings.redis_url)
    state.storage = storage or build_storage(settings)
    state.secret_store = build_secret_store(settings)
    state.telemetry_store = build_telemetry_store(settings)
    state.policy_broker = ToolPolicyBroker()
    state.executor_supervisor = ExecutorSupervisor()
    state.loop_tracker = LoopTracker(stale_multiplier=settings.loop_stale_multiplier)
    state.health = health or HealthService(
        checks=[
            DatabaseCheck(get_engine),
            EventBusCheck(state.bus),
            StorageCheck(state.storage),
            ReconcilerLoopsCheck(state.loop_tracker),
        ],
        timeout_seconds=settings.health_check_timeout_seconds,
        startup_ready=lambda: state.startup_done,
    )


def _start_background_loops(settings: Settings, state) -> list[asyncio.Task]:
    if not settings.background_loops:
        return []
    bus_ = state.bus
    storage_ = state.storage
    telemetry_store_ = state.telemetry_store
    tracker = state.loop_tracker

    def relay() -> None:
        outbox_published.inc(relay_outbox(bus_))

    def schedule() -> None:
        _scheduler_pass(storage_, telemetry_store_)

    tasks = [
        asyncio.create_task(_loop("scheduler", settings.scheduler_interval_seconds, schedule, tracker)),
        asyncio.create_task(_loop("outbox", 0.5, relay, tracker)),
        asyncio.create_task(_loop("token_cleanup", settings.token_cleanup_interval_seconds, _token_cleanup, tracker)),
    ]
    if settings.auto_cleanup_enabled:
        tasks.append(
            asyncio.create_task(
                _loop(
                    "storage_retention",
                    settings.auto_cleanup_interval_seconds,
                    lambda: _storage_retention(storage_),
                    tracker,
                )
            )
        )
    return tasks


def create_app(  # noqa: PLR0915
    settings: Settings | None = None,
    bus: EventBus | None = None,
    storage: Storage | None = None,
    health: HealthPort | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    validate_production_keys(settings)  # fail fast: missing, weak or reused keys in production
    ImageAdmissionMode.parse(settings.image_admission)  # a typo in XGPU_IMAGE_ADMISSION fails startup
    import_all_models()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.auto_migrate:
            await asyncio.to_thread(run_migrations)
        with unit_of_work() as db:
            setup_super_admin(db)
        _build_routes(app)
        app.state.startup_done = True
        if isinstance(app.state.storage, FakeStorage) and settings.storage_backend != "fake":
            logger.warning("MINIO_URL is not set: presigned URLs are fake, agents cannot transfer files")
        # Storage may come up after the backend (docker-compose, k8s): keep trying in the background.
        tasks: list[asyncio.Task] = [
            asyncio.create_task(_ensure_bucket(app.state.storage)),
            *_start_background_loops(settings, app.state),
        ]
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()

    app = FastAPI(title="xgpu", version=CORE_API_VERSION, lifespan=lifespan)
    wire_state(app, settings, bus=bus, storage=storage, health=health)

    import uuid as _uuid

    from xgpu.audit.context import reset_request_id, set_request_id
    from xgpu.telemetry.tracing import reset_trace_context, set_trace_context, start_trace_from_header

    @app.middleware("http")
    async def request_id_middleware(request, call_next):
        req_id = (request.headers.get("X-Request-Id") or str(_uuid.uuid4()))[:64]
        trace_ctx = start_trace_from_header(request.headers.get("traceparent"))
        token = set_request_id(req_id)
        trace_token = set_trace_context(trace_ctx)
        try:
            response = await call_next(request)
            response.headers["X-Request-Id"] = req_id
            response.headers["traceparent"] = trace_ctx.traceparent
            return response
        finally:
            reset_trace_context(trace_token)
            reset_request_id(token)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from xgpu.admission.api import router as admission_router
    from xgpu.agent.api import router as agent_router
    from xgpu.audit.api import router as audit_router
    from xgpu.billing.api import router as billing_router
    from xgpu.catalog.api import router as catalog_router
    from xgpu.compute.api import router as compute_router
    from xgpu.compute.import_api import router as compute_import_router
    from xgpu.compute.pools_api import router as pools_router
    from xgpu.experiments.api import router as experiments_router
    from xgpu.groups.api import router as groups_router
    from xgpu.identity.api import router as identity_router
    from xgpu.jobs.api import router as jobs_router
    from xgpu.mcp.api import router as mcp_router
    from xgpu.notifications.api import router as notifications_router
    from xgpu.web.observability import router as observability_router
    from xgpu.pipelines.api import router as pipelines_router
    from xgpu.plugins.api import router as plugins_router
    from xgpu.quotas_api import router as quotas_router
    from xgpu.secrets.api import router as secrets_router
    from xgpu.sweeps.api import router as sweeps_router
    from xgpu.telemetry.api import router as telemetry_router
    from xgpu.tenancy.api import router as tenancy_router
    from xgpu.endpoints.api import agent_router as endpoints_agent_router
    from xgpu.endpoints.api import router as endpoints_router
    from xgpu.workspaces.api import router as workspaces_router

    for router in (
        identity_router,
        tenancy_router,
        quotas_router,
        secrets_router,
        audit_router,
        admission_router,
        catalog_router,
        compute_router,
        compute_import_router,
        pools_router,
        groups_router,
        jobs_router,
        experiments_router,
        pipelines_router,
        sweeps_router,
        billing_router,
        endpoints_router,
        agent_router,
        endpoints_agent_router,
        plugins_router,
        mcp_router,
        notifications_router,
        telemetry_router,
        workspaces_router,
        observability_router,
    ):
        app.include_router(router)
    register_error_handlers(app)
    return app


def render_openapi(app: FastAPI) -> str:
    """The OpenAPI document as stable text: sorted keys, so a diff shows only real changes."""
    return json.dumps(app.openapi(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
