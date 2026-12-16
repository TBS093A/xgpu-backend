# ADR-0008: Project resource quotas are enforced at submit and in the scheduler

**Date**: 2026-12-16
**Status**: Accepted

## Context

Projects have resource quotas (`max_gpus`, `max_cpu_cores`, `max_ram_mb`, `max_concurrent_jobs`,
`max_gpu_hours`) that a project admin sets with `PUT /projects/{id}/quotas`. Until now nothing
enforced them: the reservation functions in `xgpu/quotas_policy.py` had no production caller, so
`GET` showed limits that never applied and usage that was always 0. Mutation testing found this:
none of the selected tests reached the module.

A job is not one unit of resources. A render of 100 frames is 100 independent tasks of one GPU
each, and the scheduler starts as many of them as there are free nodes. A distributed training job
is one gang of N tasks that must start together.

## Options

| | Limit checked at submit only, largest gang | At submit only, sum of all tasks | At submit and in the scheduler (selected) |
|---|---|---|---|
| What `max_gpus` limits | how big one gang may be | the total GPUs of all admitted jobs | the GPUs the project holds at once |
| 100 one-GPU tasks, `max_gpus=8` | admitted, may use 100 GPUs | refused (429) | admitted, runs 8 at a time |
| Change size | `jobs/service.py` | `jobs/service.py` | `jobs/service.py`, reconciler, planner |

For projects without a configured quota: apply the model defaults (8 GPUs, 16 jobs, …) to every
project, or apply no limit.

## Decision

1. **At submit** (`reserve_project_quota`, under the quota row lock): the number of active jobs,
   used-up GPU-hours (for GPU jobs), and that the job's largest gang fits the limits at all. A
   refusal is HTTP 429. The job's reservation ends when it reaches a terminal state, which adds the
   GPU-hours its attempts used.
2. **In the scheduler** (`ProjectQuotaUsage`, the same object in the reconciler and the placement
   planner): a gang starts only if the GPUs, CPU and RAM held by the project's active attempts, plus
   the gang's, stay within the limits. Otherwise the group waits with pending reason `QUOTA`.
3. **A project without a configured quota has no limits.** `GET /projects/{id}/quotas` then returns
   `null` in `limit` and `available`. Only `PUT` creates a quota.

## Consequences

- Existing projects behave as before until an admin sets a quota.
- `used` now means what active attempts hold (GPUs, CPU, RAM) and running jobs; `reserved` means
  admitted jobs waiting to start.
- The frontend must show a `null` limit as "no limit".
- `PREEMPT_EXCESS` still only names the jobs over a lowered limit; nothing stops them automatically.
