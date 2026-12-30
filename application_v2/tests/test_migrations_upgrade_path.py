"""Multi-version Alembic migration upgrade & downgrade path tests on real PostgreSQL.

Proves that upgrading an existing populated database from an older schema revision (0030) through
all subsequent migrations to head preserves existing tenant, server, and catalog rows and populates
all newly added columns cleanly, and that the latest revision's downgrade/upgrade round-trips.
"""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, make_url, text


def _alembic_config(db_url: str) -> Config:
    from xgpu.app import APP_DIR

    cfg = Config(str(APP_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(APP_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@contextmanager
def _ephemeral_postgres_db():
    base = make_url(os.environ["DATABASE_URL"])
    temp_name = f"{base.database}_mig_{uuid.uuid4().hex[:8]}"
    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{temp_name}"'))
        yield base.set(database=temp_name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = :db AND pid <> pg_backend_pid()"
                ),
                {"db": temp_name},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{temp_name}"'))
        admin.dispose()


def test_alembic_upgrade_path_preserves_data_from_0030_to_head_and_roundtrips_latest() -> None:
    from xgpu.config import get_settings

    prev_env = os.environ.get("DATABASE_URL")
    with _ephemeral_postgres_db() as temp_url:
        os.environ["DATABASE_URL"] = temp_url
        get_settings.cache_clear()
        try:
            cfg = _alembic_config(temp_url)

            # 1. Start from historical release schema (rev 0030) and seed realistic rows
            command.upgrade(cfg, "0030")
            engine = create_engine(temp_url)
            try:
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            "INSERT INTO users (login, email, password, is_active, is_banned, role) "
                            "VALUES ('mig_owner', 'mig@example.com', 'hash', true, false, 'ADMIN')"
                        )
                    )
                    uid = conn.execute(text("SELECT id FROM users WHERE login = 'mig_owner'")).scalar_one()
                    conn.execute(
                        text(
                            "INSERT INTO servers (name, user_id, token_hash, status, capabilities, gpu, tasks_limit) "
                            "VALUES ('legacy-gpu-01', :uid, 'tokhash_legacy_01', 'OFFLINE', '[]'::json, '[]'::json, 1)"
                        ),
                        {"uid": uid},
                    )
                    conn.execute(
                        text(
                            "INSERT INTO ai_models (name, user_id, path, is_public) "
                            "VALUES ('legacy-qwen', :uid, '1/ai_models/1/', false)"
                        ),
                        {"uid": uid},
                    )

                # 2. Upgrade through all 11 subsequent migrations (0031..head)
                command.upgrade(cfg, "head")

                insp = inspect(engine)
                server_cols = {col["name"] for col in insp.get_columns("servers")}
                assert {"desktop_version", "lifecycle_state", "network_interfaces", "capabilities_override"} <= server_cols
                model_cols = {col["name"] for col in insp.get_columns("ai_models")}
                assert {"architecture", "task"} <= model_cols
                assert insp.has_table("server_provisions")
                assert insp.has_table("webhooks")

                with engine.connect() as conn:
                    srv = conn.execute(
                        text("SELECT name, desktop_version, lifecycle_state FROM servers WHERE name = 'legacy-gpu-01'")
                    ).mappings().one()
                    assert srv["name"] == "legacy-gpu-01"
                    assert srv["desktop_version"] is None
                    assert srv["lifecycle_state"] == "SCHEDULABLE"

                    mdl = conn.execute(
                        text("SELECT name, architecture, task FROM ai_models WHERE name = 'legacy-qwen'")
                    ).mappings().one()
                    assert mdl["name"] == "legacy-qwen"
                    # Migration 0038 auto-backfills taxonomy from model name ('legacy-qwen' -> LLM / text-generation)
                    assert mdl["architecture"] == "LLM"
                    assert mdl["task"] == "text-generation"

                # 3. Verify latest migration cleanly downgrades and re-upgrades
                command.downgrade(cfg, "-1")
                insp_down = inspect(engine)
                assert "desktop_version" not in {col["name"] for col in insp_down.get_columns("servers")}
                command.upgrade(cfg, "head")
                insp_up = inspect(engine)
                assert "desktop_version" in {col["name"] for col in insp_up.get_columns("servers")}
            finally:
                engine.dispose()
        finally:
            if prev_env is not None:
                os.environ["DATABASE_URL"] = prev_env
            get_settings.cache_clear()
