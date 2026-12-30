# Formal Verification: Scheduler Lease Protocol (TLA+)

This directory contains a bounded TLA+ safety specification of the xGPU scheduler lease,
retry, output-publication, and billing-settlement protocol.

## Checked Safety Invariants

| Invariant | Property | Corresponding PostgreSQL Regression Test |
|---|---|---|
| `AtMostOneActiveLease` | At most one attempt holds an active GPU lease at any point in time. | `application_v2/tests/test_scheduler_invariants.py` |
| `OnlyCurrentAttemptPublishes` | A stale/expired attempt's late `SUCCEEDED` callback cannot overwrite or publish results. | `application_v2/tests/test_output_isolation.py` |
| `NoDoubleBilling` | Repeated or out-of-order terminal callbacks never double-bill a lease interval. | `application_v2/tests/test_output_isolation.py` + `test_allocation_billing.py` |

## Running TLC locally

```bash
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC \
  -config verification/scheduler/SchedulerLeases.cfg \
  verification/scheduler/SchedulerLeases.tla
```

Whenever modifying the lease state machine (`xgpu/jobs/domain.py`) or reconciler lease expiry
logic (`xgpu/scheduling/reconciler.py`), update this model first and turn any TLC counterexample
into a PostgreSQL regression test.
