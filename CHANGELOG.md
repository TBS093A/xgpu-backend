# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **lora:** resume LoRA checkpoints via safetensors + trainer_state.json on torch 2.5.x (CVE-2025-32434 safe) (#206)

## [v0.97.1] - 2026-12-30

### Fixed
- **release:** keep ghcr.io login active for SLSA OCI provenance attestation (#205)
- **lifecycle:** auto-restore SCHEDULABLE after controlled agent shutdown, scope PAT lifecycle routes, add SLSA/Cosign & repo hygiene (#194)

## [v0.97.0] - 2026-12-30

### Added
- **compute:** track desktop_version and support remote desktop_upgrade provisioning (#193)

## [v0.96.3] - 2026-12-30

### Fixed
- **tenancy:** raise PAT scope limit from 32 to 128 for multi-plugin tokens (#192)

## [v0.96.2] - 2026-12-30

### Other
- **license:** relicense platform to GNU AGPL-3.0 and Python SDK to Apache-2.0 (#191)

## [v0.96.1] - 2026-12-30

### Other
- **core:** P0/P1 scheduler invariants, duplicate callback isolation, billing properties, LoRA E2E proof & Compose sync (#190)

## [v0.96.0] - 2026-12-30

### Added
- **plugins:** auto-discover verified internal plugin service base_url on install & health-check (#189)

## [v0.95.0] - 2026-12-29

### Added
- **dx:** add zero-dependency xgpu Python SDK, CLI, reusable GitHub Action & .splat preview support (#188)

## [v0.94.0] - 2026-12-29

### Added
- **core:** Auto-Optimizer/GPU Profiler, Eval Arena (LLM-as-a-Judge) & OpenAI images/audio endpoints (#187)

## [v0.93.3] - 2026-12-29

### Other
- **e2e:** add live GPU & Core E2E runner script and GitHub Actions workflow (#186)

## [v0.93.2] - 2026-12-29

### Fixed
- **mcp:** use Experiment.user_id in experiments.list_experiments and test all read-only MCP tools (#185)

## [v0.93.1] - 2026-12-29

### Fixed
- **core:** fix compute.list_pools arg order and SHA-stamped agent update detection (#184)

## [v0.93.0] - 2026-12-29

### Added
- **core:** agent self-upgrade, colmap provisioning, outbound webhooks, extended MCP tools & auto-retention (#183)

## [v0.92.0] - 2026-12-29

### Added
- **storage,serving,pipelines:** storage quotas, >85% alerts, stale cleanup, OpenAI /v1/models & scoped endpoint API keys (#182)

## [v0.91.0] - 2026-12-29

### Added
- **catalog:** AI model taxonomy segregation (LLM, dLLM, LNN, SSM, VLM, Diffusion, Audio, Embedding) & use-case filters (#181)

## [v0.90.2] - 2026-12-29

### Fixed
- **blender:** resolve XGPU_WORK_ROOT for Windows native preview.glb export (#180)

## [v0.90.1] - 2026-12-29

### Fixed
- **catalog:** commit preview export job in POST /3d/models/{model_id}/preview (#179)

## [v0.90.0] - 2026-12-29

### Added
- **catalog,compute,blender:** storage stats & MinIO capacity, server availability, .blend GLB preview & Blender 5.2 socket fix (#178)

## [v0.89.3] - 2026-12-29

### Fixed
- **blender,catalog:** Blender 5.x compositor support, --python-exit-code 1 & manifest-backed render files (#177)

## [v0.89.2] - 2026-12-29

### Fixed
- **serving,workloads:** update llama.cpp b13800 spec-draft flags & resolve per-attempt metrics.json (#176)

## [v0.89.1] - 2026-12-29

### Fixed
- **model-quantize:** pass --allow-requantize to llama-quantize for Q8_0/Q6_K inputs (#175)

## [v0.89.0] - 2026-12-29

### Added
- **mlops,serving:** Speculative Decoding (-md), hard Evaluation Gate policy & model-quantize GGUF (#174)

## [v0.88.0] - 2026-12-29

### Added
- **mlops,serving:** Compute Pool hardware groups, Model Registry deploy & llama-cpp runtime (#173)

## [v0.87.0] - 2026-12-29

### Added
- **experiments,registry:** capture Node/GPU hardware in benchmarks and add Model Registry families list/delete API (#172)

## [v0.86.3] - 2026-12-29

### Fixed
- **serving:** gate auto 4bit quant on sm_75+ and native bf16 on sm_80+ (#171)

## [v0.86.2] - 2026-12-29

### Fixed
- **serving:** enrich finalized streaming requests with worker usage & timings (#170)
