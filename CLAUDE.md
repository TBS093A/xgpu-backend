# xgpu-backend

xgpu is a GPU job platform. Users submit jobs, workload plugins split them into tasks, a
reconciling scheduler places tasks on nodes, and a node agent (Go, `xgpu-agent` repo) pulls work
over a heartbeat and runs it in containers. Files move only through presigned storage URLs.
The plan and each stage's status are in `ROADMAP.md`. Architecture notes are in `docs/architecture/`,
and decisions are in `docs/adr/`.

All code lives in `application_v2/` (package `xgpu`, ASGI entrypoint `main:app`). There is no other
application in this repository.

## Engineering rules

These are the rules every change must respect. `.claude/agents/reviewer.md` checks diffs against them.

1. **Hexagonal modules.** Each `xgpu/<module>/` keeps its domain in the middle and its adapters at
   the edges. HTTP (FastAPI) lives only in `api.py` / `*_api.py`, `auth/deps.py`, `authz/guards.py`,
   `xgpu/web/` (shared HTTP helpers) and `app.py`. Services, domain and models raise the domain
   errors of `xgpu/errors.py` (`NotFoundError`, `AccessDeniedError`, `ConflictError`, ...), never
   `HTTPException`, and `xgpu/web/errors.py` answers them with the same `{"detail": ...}` body.
   `import-linter` (`application_v2/.importlinter`) enforces this in CI; its `ignore_imports`
   names only the API layer.
2. **One place for each rule.** Do not reimplement these rules anywhere else:
   - job/task/attempt state transitions: `xgpu/jobs/domain.py`
   - who may read or change a shared resource: `xgpu/authz/policy.py` (guards in `authz/guards.py`)
   - workload logic (splitting, params, results): the workload in `xgpu/workloads/`, with the
     shared plumbing in `workloads/base.py`
   - placement: `xgpu/scheduling/` (reconciler, planner)
   - plugin manifest contract: `xgpu/plugins/contract.py` and `validation.py` (`CORE_API_VERSION`)
   - quotas and priorities: `quotas_policy.py`; credits and budgets: `xgpu/billing/`
3. **No copy-pasted logic.** Extract shared code into the module that owns the rule.
4. **Tests next to every change**, run with pytest against real PostgreSQL. The scheduler relies on
   `FOR UPDATE SKIP LOCKED` and advisory locks, so never mock the database or use SQLite.
5. **Migrations only through Alembic** (`application_v2/migrations/versions/NNNN_<name>.py`, next
   free number). Never change a migration that has already been merged.
6. **Security defaults.** Clients only ever get presigned URLs. Tokens are hashed at rest. Untrusted
   nodes are sandboxed. Secrets never appear in API responses or logs. Anything that runs on a node
   goes through artifact admission (`xgpu/admission/`).
7. **The HTTP contract is committed.** `application_v2/openapi.json` must match the app
   (`tests/test_openapi_snapshot.py`). Regenerate it in the same change as the route or schema,
   and say in the PR what a client sees differently. The frontend's CI checks its calls against
   the copy on `develop`, so removing or renaming an operation the frontend uses needs a frontend
   change first (or an entry in its `api-contract-exceptions.json`).

## Commands

Run these from `application_v2/`. CI and the image run **Python 3.12**; the pinned dependencies also
install on 3.11.

```bash
# throwaway PostgreSQL for the suite (it drops and recreates the public schema)
docker run -d --name xgpu-test-pg -p 127.0.0.1:55432:5432 \
  -e POSTGRES_USER=xgpu -e POSTGRES_PASSWORD=xgpu -e POSTGRES_DB=xgpu_test postgres:16

export TEST_DATABASE_URL=postgresql://xgpu:xgpu@127.0.0.1:55432/xgpu_test
pytest -n 4 tests                             # whole suite, 4 workers (one database each)
pytest tests/test_jobs_flow.py -k cancel      # one area
pytest --cov=xgpu --cov-report=term tests     # with coverage (CI gate: see pre-merge.yml)
ruff check --config ruff.toml .               # lint (CI runs the same)
lint-imports                                  # layer contracts (.importlinter)
alembic revision -m "<what>"                  # then rename to the next NNNN_ number
XGPU_UPDATE_OPENAPI=1 pytest tests/test_openapi_snapshot.py   # regenerate openapi.json
tox -e test                                   # the same suite in a clean virtualenv
```

The whole control plane runs locally with `docker compose up -d` from the repo root (see README).

## Tests

- Fixtures are in `tests/conftest.py`: `client` (FastAPI TestClient), `api` (helpers to log in,
  register nodes and drive jobs), `bus` (in-memory event bus) and `storage` (fake storage).
- Name a test file after the **behaviour** it covers (`test_preemption.py`), never after a review
  round or ticket id. A ROADMAP id may appear in a docstring, not in a file or test name. When a
  file grows to cover unrelated behaviours, split it rather than naming it after a batch of work.
- A bug fix starts with a failing test that reproduces it.

## Workflow

- `ci-gate.py`, `build-pr-comment.py` and `ci-shared.py` come from
  [TBS093A/xgpu-ci](https://github.com/TBS093A/xgpu-ci), pinned in `.github/ci-shared.lock`.
  Never edit them here: the `shared-ci` check fails on that. Change them in xgpu-ci, then run
  `python3 ci-shared.py update <commit>`. This repository's rows of the PR comment table are in
  `.github/ci-gates.json`.
- Branch from `develop`: `feat/…`, `fix/…`, `docs/…`, `chore/…`. PRs target `develop`.
- Commits follow Conventional Commits with a scope: `feat(servers): …`, `fix(security): …`.
- The PR description says **what** changed and **why this way** (alternatives considered, the rule
  from above it relies on). The human reviewer reads the diff and that section.
- `pre-merge` (`.github/workflows/pre-merge.yml`) is the gate. It runs gitleaks, ruff,
  import-linter, pytest with coverage, Semgrep, Trivy (fs, config, image) and an image smoke test.
  `post-merge` reruns it on `develop` together with the frontend UI tests, and `release` publishes
  the image.
- `mutation` (weekly and by hand) runs mutmut on the rule modules listed in
  `application_v2/setup.cfg` and reports surviving mutants. When you change one of those modules,
  run `mutmut run` locally (see `tests/README.md`). Do not leave a new survivor in the code you
  changed without a reason.
- `scripts/eval_reviewer.py` checks the `reviewer` subagent on seeded changes in
  `.claude/evals/reviewer/cases/` (each breaks one rule above, or is a harmless control). Run it
  after changing `reviewer.md` or this file's rules, and add a case when the reviewer misses
  something in a real PR. Each case is one billed Claude run.
- Plugins (`xgpu-plugin-infra`, `xgpu-plugin-harness`, `xgpu-plugin-artex`) are separate repos.
  Their CI validates their `plugin.manifest.json` with this repo's `xgpu.plugins`, and this repo's
  CI validates their latest released manifests (`plugin-manifests` job). Bump `CORE_API_VERSION`
  (minor for additions, major for breaking changes) when the plugin-facing API changes, and
  document the change in `docs/architecture/plugin-contract-v1.md`.

## Project slash commands

- `/stage <ROADMAP item>`: take one ROADMAP item through plan → failing tests → code → docs →
  ROADMAP update.
- `/adr <decision>`: draft an ADR in `docs/adr/`.
- `/review`: run the `reviewer` subagent on the current diff against the rules above. On GitHub,
  the `ai-review` label on a PR runs the same subagent in CI (`.github/workflows/ai-review.yml`,
  advisory and billed, and only when the `ANTHROPIC_API_KEY` secret is set).

## Do not

- Do not read `.env*` files or commit them. They hold real secrets.
- Do not add FastAPI imports outside the API layer, and do not add entries to the `ignore_imports`
  of `.importlinter`.
- Do not weaken a CI gate (thresholds, severities, `.security/exceptions.json`) to make a PR pass
  without saying so in the PR.
- Do not add a `# noqa: C901` / `PLR0911` / `PLR0912` / `PLR0915` to a function. The ones in the
  code are the baseline from when ruff began checking function size and complexity
  (`application_v2/ruff.toml`); split the function instead, and drop its noqa when you do.
