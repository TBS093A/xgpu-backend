# ADR-0003: Scheduling as a reconciliation loop over PostgreSQL, not a message queue

**Status:** Accepted
**Date:** 2026-12-05 (decided in `a92fd92`, PR #26). Backfilled on 2026-12-15 from the code and
the history. The options below are reconstructed, because the original discussion was not
written down.

## Context

Work has to be placed on nodes that:
- come and go (heartbeats, NAT, home machines);
- differ in GPUs and labels;
- can lose an attempt in the middle.

Gangs (DDP) must start all-or-nothing on one site. Quotas, priorities, budgets and preemption
decide what runs first. Several API replicas serve the agents at the same time. v1 delegated
renders to a Jenkins pipeline (ADR-0002).

## Options

1. **A message queue** (Celery/RabbitMQ or Redis lists): push a task, a worker takes it. Simple
   for independent tasks. But the queue does not know the node's GPUs, the quota, the gang or
   the lease, so every placement rule needs a second source of truth next to the queue, plus
   reconciliation between the two.
2. **An external scheduler** (Kubernetes, Slurm, Nomad). Mature placement, but every node has to
   join that cluster. The platform's nodes are other people's machines behind NAT (ADR-0004).
   Kubernetes stays available as one execution backend (`xgpu/execution/`, `ed22da7`).
3. **A reconciliation loop over PostgreSQL.** Desired state (pending task groups, leases) and
   observed state (heartbeats) live in the same tables. Each pass compares them and acts.

## Decision

Option 3 (`xgpu/scheduling/reconciler.py:1-15`). Each pass:
1. expires leases (LOST, then a retry or a failure);
2. marks silent servers OFFLINE;
3. places pending groups (filter, then score; gangs all-or-nothing) and records a `PendingReason`
   when a group cannot start;
4. re-derives job statuses;
5. advances pipelines.

Concurrency:
- Only one replica runs a pass, through a transaction-scoped advisory lock
  (`reconciler.py:88-89`, `pg_try_advisory_xact_lock`).
- Rows are locked with `FOR UPDATE SKIP LOCKED` (`reconciler.py:99`, `:122`, `:371`), so an
  agent's heartbeat is never blocked by a pass and a pass never waits for a request.
- Lock order is the job first, then its groups, tasks and attempts (`xgpu/jobs/service.py:6-9`).

Attempts hold leases (`XGPU_LEASE_SECONDS`, default 60) that heartbeats renew, and servers time
out after `XGPU_HEARTBEAT_TIMEOUT` (default 30) (`xgpu/config.py:100-101`).

The main reason: placement depends on state that already lives in PostgreSQL (servers, quotas,
budgets, leases). Deciding in the same transaction that records the decision leaves nothing to
reconcile between a queue and the database.

## Consequences

- Correctness depends on PostgreSQL locking semantics. Tests run against real PostgreSQL, and the
  database is never mocked and never SQLite (`CLAUDE.md`, rule 4; `tests/conftest.py`).
- Every new code path that changes an attempt or a job keeps the lock order. A path that waits
  for locks takes the job with `lock_attempt`, and the scheduler side uses SKIP LOCKED. Breaking
  the order causes deadlocks under load, not test failures, so reviewers check it.
- Throughput is bounded by one pass at a time on one database. `xgpu_scheduler_passes_total` in
  `/metrics` (`xgpu/observability.py:7`) shows the pass rate. What to do if a pass becomes too
  slow is **not decided**. Sharding passes by site or pool is one option.
- State transitions stay in `xgpu/jobs/domain.py` (`CLAUDE.md`, rule 2). The reconciler calls
  them; it never sets a status itself.
