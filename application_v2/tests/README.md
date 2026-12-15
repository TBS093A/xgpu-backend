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

## The HTTP contract (`openapi.json`)

`application_v2/openapi.json` is the committed OpenAPI document of the app.
`test_openapi_snapshot.py` fails when a route, parameter or schema changes and the file does not.
Regenerate it and commit it with the change, so the PR diff shows the contract change:

```bash
XGPU_UPDATE_OPENAPI=1 pytest tests/test_openapi_snapshot.py
```

The frontend's CI checks its API calls against the file on `develop`. A removed or renamed
endpoint therefore breaks the frontend's next PR unless the frontend changes with it.

**Warning:** the tests drop and recreate the `public` schema of `TEST_DATABASE_URL`, so never
point it at a database you care about.

CI also measures line coverage (`pytest --cov=xgpu`) and fails below the `COVERAGE_MIN` of
`pre-merge.yml`. Raise that floor when coverage goes up; never lower it to let a PR through.
