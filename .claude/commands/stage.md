---
description: Take one ROADMAP.md item through plan, failing tests, code, docs and the ROADMAP update
argument-hint: <ROADMAP item, e.g. "Stage 3 Next: verification for EXR">
---

Deliver this ROADMAP item: $ARGUMENTS

Work through these steps in order. Stop and ask me only at the checkpoint in step 2.

1. **Locate.** Find the item in `ROADMAP.md` and quote it. Read the architecture note in
   `docs/architecture/` that covers it, if there is one. Find the modules that own the rules it
   touches (`CLAUDE.md` → "One place for each rule"). With `rag-local` available, use
   `search` (English keywords plus `alt_queries`), `symbol` and `history` for this step, and
   `dependencies(..., direction="in", depth=2)` on every function you plan to change. Also list
   the frontend `CALLS_API` callers of any endpoint you touch.
2. **Plan (checkpoint).** Write a short plan:
   - the behaviour, written as a list of test cases
   - the files to change, and which module owns each new rule
   - any migration, new environment variable, or `CORE_API_VERSION` bump
   - the design choice and the alternative you rejected, one sentence each
   If a decision would be hard to reverse (schema, public API, plugin contract), propose an ADR
   (`/adr`). Then wait for my go-ahead.
3. **Tests first.** Write the tests for the behaviour and run them. They must fail for the right
   reason.
4. **Code.** Write the smallest change that makes them pass, within the rules in `CLAUDE.md`.
   Then run the whole suite, `ruff check --config ruff.toml .` and `lint-imports` from
   `application_v2/`.
5. **Docs.** Update the README section for the feature, the architecture note, and
   `compose.env.example` for new settings.
6. **ROADMAP.** Tick the item, or rewrite it to say what is done and what is next, in the same
   style as the items around it.
7. **Review.** Run the `reviewer` subagent on the diff and fix what it confirms.
8. **Summary.** End with a PR description: what changed, why this way, how it was tested, and
   what is left for later.
