# ADR-0002: A modular monolith with hexagonal modules, on PostgreSQL only

**Status:** Accepted
**Date:** 2026-12-05 (decided in `a92fd92`, PR #26). Backfilled on 2026-12-15 from the code and
the history. The options below are reconstructed, because the original discussion was not
written down.

## Context

The v1 backend was a single `main.py`. It used MongoDB (`pymongo`), apscheduler and a Jenkins
pipeline to run renders (`JENKINS_URL_REDNER_JOB_ENDPOINT_PIPELINE`, `git show a92fd92^:application_v2/main.py`).
The platform it had to become (`ROADMAP.md`) needs:
- job, task and attempt state machines with transactional updates;
- a scheduler that locks rows;
- billing, quotas, tenancy and an audit trail.

These all reference each other, and one person develops them.

## Options

1. **Keep growing `main.py`.** Cheapest now. With no boundaries, every rule ends up copied into
   the endpoints that need it, which `263ab4c` found and fixed for the 10 group-sharing endpoints.
2. **Microservices** (scheduler, catalog, billing, identity as services). They scale and deploy
   apart, but every rule that crosses them (a job's cost, its quota, its owner) becomes a
   distributed transaction or eventual consistency. That is a lot of operational weight for one
   team.
3. **A modular monolith** (`application_v2/xgpu`, one package and one database). Each module keeps
   its domain in the middle and its adapters at the edges, and the boundaries are enforced
   inside one process.

## Decision

Option 3, on **PostgreSQL only**:
- MongoDB, LDAP, Jenkins and apscheduler were removed (`a92fd92`).
- The schema changes only through Alembic (`application_v2/migrations/`).
- Every replica can run the migrations at startup, and a PostgreSQL advisory lock makes them take
  turns (`application_v2/migrations/env.py:26-34`, `79edf44`).

The main reason: the rules that matter (state transitions, permissions, quotas, credits) must
change in one transaction. One relational database gives that, and the module boundaries keep
the code from collapsing back into option 1.

Integrations that are not core, or that run untrusted code, stay outside the process as plugins
with a versioned contract (`docs/architecture/plugin-contract-v1.md`, PLG01). The monolith is
the core, not everything.

## Consequences

- Each rule has one home module (`CLAUDE.md`, "One place for each rule"). The reviewer subagent
  checks diffs against that list.
- HTTP stays in the API layer (`api.py`, `*_api.py`, `auth/deps.py`, `authz/guards.py`, `app.py`).
  `application_v2/.importlinter` enforces it in CI with three contracts. Its `ignore_imports` is a
  list of known debt, never a pattern to copy.
- Splitting a module out later stays possible, because modules talk through services and events
  (ADR-0005), not through each other's tables. Every cross-module query added makes that harder.
- One database is a single point of failure. `docs/operations/ha-backup-restore-runbook.md` covers
  it.
