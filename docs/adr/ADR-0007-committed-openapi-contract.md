# ADR-0007: The HTTP contract is committed as openapi.json and checked by the frontend

**Status:** Proposed. It is implemented in TBS093A/xgpu-backend#109 and TBS093A/xgpu-frontend#49,
and becomes Accepted when both are merged.
**Date:** 2026-12-15

## Context

The frontend (`xgpu-frontend`, plain JS) calls about 88 backend operations through
`src/services/`. A backend PR that removed or renamed an operation passed its own CI. The break
then showed only in the UI tests, which run on frontend PRs only with the `e2e` label and in
post-merge, or in production. The plugin manifests already have a contract check between the
repositories (`plugin-manifests` job, `scripts/check_plugin_manifests.py`). The HTTP API had
none.

## Options

1. **Rely on the UI tests (Playwright).** They test real flows end to end, but cover only the
   scenarios that exist, need a built image and a running backend, and are not run on every PR.
2. **Generate a typed client** (openapi-typescript) and type-check the frontend. This is the
   strongest check, but it needs TypeScript or JSDoc types across a JS codebase. That is a large
   migration, and it still needs the schema to be published somewhere.
3. **Commit the OpenAPI document in the backend, and check the frontend's calls against it
   statically.** It is cheap, runs on every PR in seconds, and makes each contract change visible
   in the backend PR's diff.

## Decision (proposed)

Option 3:
- `application_v2/openapi.json` is rendered with sorted keys by `render_openapi()` in
  `xgpu/app.py`. `tests/test_openapi_snapshot.py` fails when the app and the file differ, and
  `XGPU_UPDATE_OPENAPI=1` regenerates the file.
- `CLAUDE.md` rule 7: the regenerated file goes in the same change as the route or schema, and
  the PR says what a client sees differently.
- In the frontend, `scripts/check_api_contract.py` resolves the calls in `src/` and fails on any
  `(METHOD, path)` that the snapshot on backend `develop` does not have. Exceptions need a reason
  in `api-contract-exceptions.json`.

Option 2 stays open for later. The snapshot is what it would be generated from.

## Consequences

- Removing or renaming an operation the frontend uses breaks the frontend's next PR. The order
  is: frontend change first (or an exception with a reason), then the backend change.
- The static check proves that a path and method exist, not that the request and response
  shapes match. Shape changes are visible in the snapshot diff for the reviewer, and the UI tests
  still cover them end to end.
- Calls whose path is built from a function parameter cannot be resolved statically. Today that
  is only the generic helpers in `services/resource.js` (7 of 88). The frontend's `CLAUDE.md`
  rule 8 asks new code to build paths the checker can resolve.
