# ADR-0009: A project quota limit may be empty (no limit)

**Date**: 2026-12-17
**Status**: Accepted

## Context

ADR-0008 made a project without a quota unlimited. Once an admin had set a quota, though, there was
no way back. The five limits were `NOT NULL`, the API had no `DELETE`, and `PUT` treated `null` as
"leave unchanged". The first `PUT` also filled every limit it was not given with a model default
(8 GPUs, 64 cores, 256 GiB RAM, 16 jobs, 1000 GPU-hours). An admin who meant to cap only GPUs
capped everything else as well, and the frontend had to require all five fields on the first save.

## Options

| | `DELETE /projects/{id}/quotas` | Each limit may be empty (selected) |
|---|---|---|
| Lift one limit, keep the others | no: all or nothing | yes |
| GPU-hours already used | lost with the row | kept |
| Schema change | none | five columns become nullable (migration 0031) |
| Form | a separate "remove limits" action | an empty field means no limit |

## Decision

1. Each of `max_gpus`, `max_cpu_cores`, `max_ram_mb`, `max_concurrent_jobs` and `max_gpu_hours`
   may be `NULL`: no limit for that resource. Every rule in `quotas_policy.py` (at submit, in the
   scheduler, `PREEMPT_EXCESS`, the summary) skips an empty limit, and its `limit` and `available`
   are `null`, as for a project with no quota.
2. `PUT /projects/{id}/quotas` keeps a limit that is left out of the body and lifts one sent as
   `null`. In `update_project_quota`, `UNCHANGED` (the default) keeps a limit and `None` lifts it.
3. A new quota starts with every limit empty: the first `PUT` sets only the limits it names.
4. The guaranteed minimum is checked against `max_gpus` only when `max_gpus` is set.

## Consequences

- Existing quotas keep their values. A project that relied on the hidden defaults of a first save
  keeps them, because they were stored.
- A quota with all limits empty behaves like no quota but still counts used GPU-hours and keeps its
  reduction policy.
- The frontend form can leave fields empty and send `null` for them.
- Downgrading migration 0031 sets empty limits back to the old defaults.
