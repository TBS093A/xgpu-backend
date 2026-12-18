# Tests

The suite runs against a real PostgreSQL (the scheduler relies on `FOR UPDATE SKIP LOCKED` and
advisory locks). The schema is created through the Alembic migrations, and every test starts from
empty tables. The event bus is in-memory and storage is fake, so no MinIO is needed. Redis is
needed only for `test_redis_bus.py`, which is skipped without `TEST_REDIS_URL`.

CI and the image run Python 3.12; the pinned dependencies also install on 3.11.

```bash
docker run -d --name xgpu-test-pg -p 127.0.0.1:55432:5432 \
  -e POSTGRES_USER=xgpu -e POSTGRES_PASSWORD=xgpu -e POSTGRES_DB=xgpu_test postgres:16

cd application_v2
TEST_DATABASE_URL=postgresql://xgpu:xgpu@127.0.0.1:55432/xgpu_test tox -e test
# or, inside a py3.12 virtualenv with requirements-dev.txt installed:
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

### Mutation testing

Coverage says a line ran. It does not say a test would notice if the line were wrong. mutmut
answers that second question for the modules that own a rule (rule 2 of `CLAUDE.md`). It makes
one small change at a time to the code, such as `<` to `<=`, `and` to `or`, or a value to `None`,
and reruns the tests that reach the changed function. A mutant that every test still passes on
has "survived": the rule could change that way and CI would stay green.

The mutated modules and the tests they are checked against are listed in `../setup.cfg`. The
modules are the state transitions, the access policy, quotas, preemption, and placement
resources and selectors. The tests are the files that pin those rules, not the whole suite,
because `transition()` alone is reached by hundreds of scenario tests. A new test file for one of
these modules goes on that list too, or mutmut never runs it.
`tests/test_mutation_test_selection.py` fails when a test file imports a mutated module and is
not listed. `jobs/domain.py` is the exception, because its status enums are imported everywhere.

```bash
cd application_v2
TEST_DATABASE_URL=postgresql://xgpu:xgpu@127.0.0.1:55432/xgpu_test mutmut run --max-children 2
mutmut results                                # survivors only
mutmut show <mutant name>                     # the diff of one
python ../scripts/mutation_report.py --markdown report.md --json report.json
```

Each mutant runs in its own process with its own pytest session. Under mutmut
(`MUTANT_UNDER_TEST`), `conftest.py` gives that session a clone of the migrated test database
(`CREATE DATABASE ... TEMPLATE`, ~0.2 s) instead of rebuilding the schema, and drops the clone
afterwards. Mutants can therefore run in parallel. The `mutation` workflow runs weekly on
`develop` and by hand on any branch, and puts the score per module and every survivor's diff in
the run summary. It is a report, not a gate.

When a survivor shows a real gap, add a test that fails on that mutant (`mutmut show` gives the
diff). When the mutant is harmless, for example it only changes a log message, leave it.

CI also measures line coverage (`pytest --cov=xgpu`) and fails below the `COVERAGE_MIN` of
`pre-merge.yml`. Raise that floor when coverage goes up; never lower it to let a PR through.
