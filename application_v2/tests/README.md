# Tests

The suite runs against a real PostgreSQL (the scheduler relies on `FOR UPDATE SKIP LOCKED` and
advisory locks). The schema is created through the Alembic migrations, and every test starts from
empty tables. The event bus is in-memory and storage is fake, so no MinIO is needed. Redis is
needed only for `test_redis_bus.py`, which is skipped without `TEST_REDIS_URL`.

The pinned dependencies (pydantic 2.2.1) need Python 3.11.

```bash
docker run -d --name xgpu-test-pg -p 127.0.0.1:55432:5432 \
  -e POSTGRES_USER=xgpu -e POSTGRES_PASSWORD=xgpu -e POSTGRES_DB=xgpu_test postgres:16

cd application_v2
TEST_DATABASE_URL=postgresql://xgpu:xgpu@127.0.0.1:55432/xgpu_test tox -e test
# or, inside a py3.11 virtualenv with requirements-dev.txt installed:
TEST_DATABASE_URL=postgresql://xgpu:xgpu@127.0.0.1:55432/xgpu_test pytest tests
```

CI runs the same suite in the `unit-tests` job of `.github/workflows/pre-merge.yml` (PostgreSQL 16
and Redis as services, so the Redis bus tests run there too).

**Warning:** the tests drop and recreate the `public` schema of `TEST_DATABASE_URL`, so never
point it at a database you care about.

### Running in parallel

`pytest -n 4 tests` runs the suite on 4 workers (pytest-xdist; CI does the same). Each worker
creates and uses its own database on the same server, `xgpu_test_gw0`, `xgpu_test_gw1`, ..., so
the `TEST_DATABASE_URL` user needs `CREATEDB` (the `POSTGRES_USER` of the container above has it).
A worker's tests still run one after another, and they never share tables or advisory locks.

### What a test's setup costs

The app is built once per session (the `app` fixture): building its ~200 routes took over a
second, longer than most tests. The `client` fixture gives each test a fresh `app.state` through
`xgpu.app.wire_state`, so a test that replaces `app.state.storage` or sets
`app.state.plugin_transport` does not leak into the next one. `clean_tables` truncates only the
tables the previous test wrote to, or whose sequence it used.

CI also measures line coverage (`pytest --cov=xgpu`) and fails below the `COVERAGE_MIN` of
`pre-merge.yml`. Raise that floor when coverage goes up; never lower it to let a PR through.
