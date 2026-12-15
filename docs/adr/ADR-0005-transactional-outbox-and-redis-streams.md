# ADR-0005: Events through a transactional outbox, published to Redis Streams

**Status:** Accepted
**Date:** 2026-12-05 (decided in `a92fd92`, PR #26). Backfilled on 2026-12-15 from the code and
the history. The options below are reconstructed, because the original discussion was not
written down.

## Context

The UI follows a job live (`WS /jobs/{job_id}/events`, `xgpu/jobs/api.py:453`) and a server's
metrics. Events come from state changes in the API, the agent protocol and the scheduler.
Several API replicas run, and a websocket client may be connected to a replica other than the
one that made the change. An event must not be published for a change that rolled back, and it
must not be lost for one that committed.

## Options

1. **Publish directly to a broker** inside the request. If the transaction then rolls back, the
   event is a lie. If the broker is down, the request fails or the event is lost.
2. **PostgreSQL `LISTEN/NOTIFY`.** Transactional and needs no extra service, but notifications are
   not stored: a replica that was not listening misses them, and payloads are small.
3. **A transactional outbox,** relayed to a bus. The change and its event are one commit, and a
   relay publishes committed events later.

## Decision

Option 3:
- `emit()` adds an `outbox` row in the caller's transaction (`xgpu/events/outbox.py:1-5`, `:37-38`).
- `relay_outbox()` publishes unpublished rows in id order and is safe on several replicas
  (`FOR UPDATE SKIP LOCKED`, `outbox.py:41-60`). A failed publish is retried on the next run.
- The bus is a port with two adapters (`xgpu/events/bus.py:1-10`):
  - `RedisStreamsBus` in production: every replica reads the same streams, capped with an
    approximate `maxlen` (`bus.py:120-131`);
  - `InMemoryBus` for tests and local runs.

The main reason: an event exists if and only if its change committed, without a distributed
transaction.

## Consequences

- Delivery is at least once and ordered per relay batch. Subscribers must tolerate a repeated
  event, and the job websocket sends a snapshot first, then events.
- Events are notifications for the UI, not the source of truth: state lives in PostgreSQL.
  Redis Streams are capped, so a subscriber that was away re-reads the state instead of
  replaying history.
- Redis is a dependency of production. Readiness reports it (`EventBusCheck` in `xgpu/health`,
  `docs/architecture/readiness-and-degradation.md`).
- Every state change that the UI shows calls `emit()` in the same transaction. A change made
  outside a service function and without `emit()` is invisible live, and reviewers check for it.
