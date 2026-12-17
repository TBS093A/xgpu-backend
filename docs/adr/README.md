# Architecture Decision Records

One file per decision: `ADR-NNNN-<kebab-title>.md`, numbered in order. `/adr <decision>` drafts a
new one (`.claude/commands/adr.md`). An accepted ADR is not rewritten. A later decision supersedes
it in a new ADR, and the old one gets `Status: Superseded by ADR-NNNN`.

| ADR | Decision | Status |
|---|---|---|
| [0001](ADR-0001-artex-engine-adapter.md) | Security harness: XGPU control ports and a swappable `EngineAdapter` | Accepted |
| [0002](ADR-0002-modular-monolith-on-postgresql.md) | A modular monolith with hexagonal modules, on PostgreSQL only | Accepted (backfilled) |
| [0003](ADR-0003-reconciling-scheduler-in-postgresql.md) | Scheduling as a reconciliation loop over PostgreSQL, not a message queue | Accepted (backfilled) |
| [0004](ADR-0004-pull-based-node-agent.md) | Nodes pull work over a heartbeat; Core never connects to a node | Accepted (backfilled) |
| [0005](ADR-0005-transactional-outbox-and-redis-streams.md) | Events through a transactional outbox, published to Redis Streams | Accepted (backfilled) |
| [0006](ADR-0006-presigned-urls-only-for-files.md) | Files move only through presigned URLs; the API never proxies them | Accepted (backfilled) |
| [0007](ADR-0007-committed-openapi-contract.md) | The HTTP contract is committed as `openapi.json` and checked by the frontend | Proposed |
| [0008](ADR-0008-project-quotas-at-submit-and-in-the-scheduler.md) | Project resource quotas are enforced at submit and in the scheduler | Accepted |
| [0009](ADR-0009-project-quota-limits-may-be-empty.md) | A project quota limit may be empty (no limit) | Accepted |

"Backfilled" ADRs record decisions made in December 2026 before ADRs were kept. They were
reconstructed on 2026-12-15 from the code and the commits they cite. Their options are
reconstructed too, and the points still open are marked **not decided**.

Decisions recorded elsewhere, in the same spirit:
- Out-of-process plugins and the manifest contract: [plugin-contract-v1.md](../architecture/plugin-contract-v1.md) (PLG01).
- Placement, pools and taints: [compute-pools-and-placement.md](../architecture/compute-pools-and-placement.md).
