"""Test fixtures: a real PostgreSQL database (TEST_DATABASE_URL), in-memory event bus, fake storage.

The schema is created once per session through the Alembic migrations (so they are tested too);
every test starts from empty tables.
"""

from __future__ import annotations

import os
from datetime import datetime

import pytest

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
if not TEST_DATABASE_URL:
    pytest.exit("TEST_DATABASE_URL is not set (see tests/README.md)", returncode=2)


def _database_of_this_worker(url: str) -> str:
    """Under pytest-xdist (`-n 4`), give each worker its own database, `<db>_gw0`, `<db>_gw1`, ...

    Workers must not share one: every test truncates the tables, and the scheduler's advisory locks
    and SKIP LOCKED would see the other workers' rows. A database (not a schema) keeps the advisory
    locks apart too. The database is created on the same server when missing.
    """
    worker = os.getenv("PYTEST_XDIST_WORKER")
    if not worker:
        return url
    from sqlalchemy import create_engine, make_url
    from sqlalchemy import text as sql

    base = make_url(url)
    name = f"{base.database}_{worker}"
    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            if not conn.execute(sql("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}).scalar():
                conn.execute(sql(f'CREATE DATABASE "{name}"'))
    finally:
        admin.dispose()
    return base.set(database=name).render_as_string(hide_password=False)


TEST_DATABASE_URL = _database_of_this_worker(TEST_DATABASE_URL)

os.environ.update(
    {
        "DATABASE_URL": TEST_DATABASE_URL,
        "SECRET_KEY": "test-secret-at-least-32-bytes-long",  # PyJWT warns below 32 bytes for HS256
        "XGPU_AUTO_MIGRATE": "false",
        "XGPU_BACKGROUND_LOOPS": "false",
        "XGPU_EVENT_BUS": "memory",
        "XGPU_STORAGE_BACKEND": "fake",
        "XGPU_SUPER_ADMIN_USERNAME": "root",
        "XGPU_SUPER_ADMIN_PASSWORD": "root-password",
        "XGPU_SUPER_ADMIN_EMAIL": "root@example.com",
        "XGPU_LEASE_SECONDS": "60",
        "XGPU_HEARTBEAT_TIMEOUT": "30",
        "XGPU_RETRY_BACKOFF_BASE_SECONDS": "0",
    }
)

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from xgpu.config import get_settings  # noqa: E402
from xgpu.db import get_engine, reset_engine  # noqa: E402
from xgpu.events.bus import InMemoryBus  # noqa: E402
from xgpu.events.outbox import relay_outbox  # noqa: E402
from xgpu.storage.base import FakeStorage  # noqa: E402


def _migrate_from_scratch() -> None:
    from xgpu.app import run_migrations

    with get_engine().begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    run_migrations()


def _at_head(engine) -> bool:
    """True when the database was migrated to the newest revision (a stale one is rebuilt)."""
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    from xgpu.app import APP_DIR

    config = Config(str(APP_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(APP_DIR / "migrations"))
    heads = set(ScriptDirectory.from_config(config).get_heads())
    try:
        with engine.connect() as db:
            if not db.execute(text("SELECT to_regclass('public.alembic_version') IS NOT NULL")).scalar():
                return False
            return {row[0] for row in db.execute(text("SELECT version_num FROM alembic_version"))} == heads
    finally:
        engine.dispose()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _clone_for_this_mutant(base_url: str):
    """Under mutmut (`MUTANT_UNDER_TEST`), give this process a copy of the migrated database.

    mutmut runs every mutant in its own forked process, several at a time, and each one starts a
    pytest session. Rebuilding the schema in each would cost seconds per mutant, and parallel
    processes would drop it under each other. Instead the first process migrates the database of
    TEST_DATABASE_URL once (under an advisory lock), and every process clones it with
    `CREATE DATABASE ... TEMPLATE` (no migrations, ~0.2 s) and drops the clone at the end.
    Mutations never reach the schema: migrations do not import the mutated modules.
    """
    from sqlalchemy import create_engine, make_url

    base = make_url(base_url)
    clone = f"{base.database}_m{os.getpid()}"
    admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text("SELECT pg_advisory_lock(hashtext('xgpu-mutmut-template'))"))
            try:
                if not _at_head(create_engine(base)):
                    _migrate_from_scratch()
                    reset_engine()
                # Clones of processes that died without their teardown (an interrupted run).
                prefix = f"{base.database}_m"
                for (name,) in conn.execute(
                    text("SELECT datname FROM pg_database WHERE starts_with(datname, :p)"), {"p": prefix}
                ):
                    pid = name[len(prefix):]
                    if name == clone or (pid.isdigit() and not _alive(int(pid))):
                        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
                conn.execute(text(f'CREATE DATABASE "{clone}" TEMPLATE "{base.database}"'))
            finally:
                conn.execute(text("SELECT pg_advisory_unlock(hashtext('xgpu-mutmut-template'))"))
    finally:
        admin.dispose()
    clone_url = base.set(database=clone).render_as_string(hide_password=False)

    def drop() -> None:
        admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
        try:
            with admin.connect() as conn:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{clone}" WITH (FORCE)'))
        finally:
            admin.dispose()

    return clone_url, drop


@pytest.fixture(scope="session", autouse=True)
def database():
    get_settings.cache_clear()
    reset_engine()
    drop_clone = None
    if os.environ.get("MUTANT_UNDER_TEST"):
        os.environ["DATABASE_URL"], drop_clone = _clone_for_this_mutant(TEST_DATABASE_URL)
        get_settings.cache_clear()
        reset_engine()
    else:
        _migrate_from_scratch()
    yield
    reset_engine()
    if drop_clone is not None:
        drop_clone()


@pytest.fixture(scope="session")
def dirty_tables_query(database):
    """One query naming the tables a test left behind: any row, or a sequence that was used.

    TRUNCATE costs about the same for an empty table as for a full one, and most tests touch a
    handful of the ~60 tables, so truncating only these is several times cheaper. A used sequence
    counts too, so ids start at 1 again even when the rows were already deleted.
    """
    with get_engine().connect() as conn:
        tables = [
            row[0]
            for row in conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname='public' AND tablename <> 'alembic_version'")
            )
        ]
    with_rows = " UNION ALL ".join(f"SELECT '{t}' WHERE EXISTS (SELECT 1 FROM \"{t}\")" for t in tables)
    used_sequences = (
        "SELECT t.relname::text FROM pg_sequences s"
        " JOIN pg_class sc ON sc.relname = s.sequencename AND sc.relkind = 'S'"
        " JOIN pg_depend d ON d.objid = sc.oid AND d.deptype IN ('a', 'i')"
        " JOIN pg_class t ON t.oid = d.refobjid"
        " WHERE s.schemaname = 'public' AND s.last_value IS NOT NULL"
    )
    return text(f"{with_rows} UNION {used_sequences}")


@pytest.fixture(autouse=True)
def clean_tables(dirty_tables_query):
    with get_engine().begin() as conn:
        tables = ", ".join(f'"{row[0]}"' for row in conn.execute(dirty_tables_query))
        if tables:
            conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    yield


@pytest.fixture
def bus() -> InMemoryBus:
    return InMemoryBus()


@pytest.fixture
def storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture(scope="session")
def app(database):
    """The app, built once: building its ~200 routes took most of each test's setup."""
    from xgpu.app import create_app

    return create_app(bus=InMemoryBus(), storage=FakeStorage())


@pytest.fixture
def client(app, bus, storage):
    """A client on the session's app with a fresh `app.state` (this test's bus, storage, stores)."""
    from xgpu.app import wire_state

    wire_state(app, get_settings(), bus=bus, storage=storage)
    with TestClient(app) as test_client:
        yield test_client


class Api:
    """Small helpers over the HTTP API, so tests read like scenarios."""

    def __init__(self, client: TestClient, bus: InMemoryBus, storage: FakeStorage):
        self.client = client
        self.bus = bus
        self.storage = storage

    # users -------------------------------------------------------------------------------
    def user(self, login: str, password: str = "secret-password") -> dict:
        response = self.client.post(
            "/register", json={"login": login, "email": f"{login}@example.com", "password": password}
        )
        assert response.status_code == 200, response.text
        return self.login(login, password)

    def login(self, login: str, password: str) -> dict:
        response = self.client.post("/token", data={"username": login, "password": password})
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def user_id(self, headers: dict) -> int:
        return self.client.get("/users/me", headers=headers).json()["id"]

    def organization(self, headers: dict, slug: str = "acme") -> dict:
        response = self.client.post("/organizations", json={"slug": slug, "name": slug.title()}, headers=headers)
        assert response.status_code == 201, response.text
        return response.json()

    def group(self, headers: dict, name: str = "team", organization_id: int | None = None) -> dict:
        """A group in ``organization_id`` (a fresh organization of the caller by default)."""
        if organization_id is None:
            organization_id = self.organization(headers, f"org-{self.user_id(headers)}-{name}")["id"]
        response = self.client.post(
            "/groups", json={"name": name, "description": "d", "organization_id": organization_id}, headers=headers
        )
        assert response.status_code == 200, response.text
        return response.json()

    def add_member(self, admin_headers: dict, group_id: int, member_headers: dict, role: str = "USER"):
        return self.client.post(
            f"/groups/{group_id}/members",
            json={"user_id": self.user_id(member_headers), "role": role},
            headers=admin_headers,
        )

    # catalog -----------------------------------------------------------------------------
    def blend_model(self, headers: dict, name: str = "scene", extension: str = "blend") -> dict:
        """Create a model and simulate the client's upload to its presigned URL."""
        response = self.client.post(
            "/3d/models", json={"name": name, "extension": extension, "size": "12"}, headers=headers
        )
        assert response.status_code == 200, response.text
        model = response.json()
        self.storage.put(model["path"])
        return model

    def ai_model(self, headers: dict, files: dict[str, bytes] | tuple[str, ...], name: str = "model", **body) -> dict:
        """An AI model folder (a Hugging Face snapshot) with ``files`` uploaded."""
        model = self.client.post("/ai/models", json={"name": name, **body}, headers=headers).json()
        for file, data in (files.items() if isinstance(files, dict) else ((file, b"{}") for file in files)):
            self.storage.put(model["path"] + file, data)
        return model

    def dataset(self, headers: dict, files: dict[str, bytes], name: str = "inputs") -> dict:
        """A dataset with ``files`` uploaded, sealed when there are any."""
        created = self.client.post("/datasets", json={"name": name}, headers=headers).json()
        for file, data in files.items():
            self.storage.put(created["path"] + file, data)
        if not files:
            return created
        sealed = self.client.post(f"/datasets/{created['id']}/seal", headers=headers)
        assert sealed.status_code == 200, sealed.text
        return sealed.json()

    # servers / agent ---------------------------------------------------------------------
    def server(
        self,
        headers: dict,
        *,
        name: str = "node",
        shared: bool = False,
        tasks_limit: int = 1,
        capabilities=("blender-render",),
        gpu_memory_mb: int = 24_000,
        gpu_count: int | None = None,
        gpus: list[dict] | None = None,
        cpu_cores: int = 8,
        ram: str = "32GB",
        site: str = "default",
        address: str | None = None,
    ) -> dict:
        response = self.client.post(
            "/servers",
            json={
                "name": name,
                "type": "RENDER",
                "description": "test node",
                "is_shared": shared,
                "tasks_limit": tasks_limit,
            },
            headers=headers,
        )
        assert response.status_code == 200, response.text
        server = response.json()
        agent = {"Authorization": f"Bearer {server['token']}"}
        if gpus is None:
            if gpu_memory_mb:
                count = gpu_count if gpu_count is not None else max(1, tasks_limit)
                gpus = [
                    {"index": idx, "uuid": f"GPU-{server['id']}-{idx}", "name": "RTX", "memory": gpu_memory_mb}
                    for idx in range(count)
                ]
            else:
                gpus = []
        response = self.client.put(
            "/agent/v1/self",
            json={
                "gpu": gpus,
                "cpu": {"cores": cpu_cores},
                "ram": ram,
                "capabilities": list(capabilities),
                "site": site,
                "address": address,
            },
            headers=agent,
        )
        assert response.status_code == 200, response.text
        return {"id": server["id"], "agent": agent}

    def heartbeat(self, server: dict, running=()) -> dict:
        response = self.client.post(
            "/agent/v1/heartbeat", json={"running_attempt_ids": list(running)}, headers=server["agent"]
        )
        assert response.status_code == 200, response.text
        return response.json()

    def event(self, server: dict, attempt_id: int, **body) -> dict:
        response = self.client.post(f"/agent/v1/attempts/{attempt_id}/events", json=body, headers=server["agent"])
        assert response.status_code == 200, response.text
        return response.json()

    # jobs --------------------------------------------------------------------------------
    def render_job(self, headers: dict, model_id: int, **params) -> dict:
        body = {"workload_type": "blender-render", "params": {"model_id": model_id, **params}}
        response = self.client.post("/jobs", json=body, headers=headers)
        assert response.status_code == 201, response.text
        return response.json()

    def job(self, headers: dict, job_id: str) -> dict:
        response = self.client.get(f"/jobs/{job_id}", headers=headers)
        assert response.status_code == 200, response.text
        return response.json()

    # background work, driven explicitly -----------------------------------------------------
    def schedule(self, now: datetime | None = None):
        from xgpu.scheduling.reconciler import run_once

        return run_once(self.storage, now)

    def relay(self) -> int:
        return relay_outbox(self.bus)


@pytest.fixture
def api(client, bus, storage) -> Api:
    return Api(client, bus, storage)
