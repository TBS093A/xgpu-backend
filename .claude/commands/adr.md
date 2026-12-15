---
description: Draft an Architecture Decision Record in docs/adr/
argument-hint: <the decision, e.g. "domain errors instead of HTTPException in services">
---

Draft an ADR for: $ARGUMENTS

1. Read `docs/adr/` (format and the next free number, `ADR-NNNN-<kebab-title>.md`) and the code
   and docs the decision affects. Quote the facts you rely on with `path:line`.
2. Write the ADR in this structure, briefly and in plain words:
   - `# ADR-NNNN: <title>`
   - **Status:** Proposed, **Date:** today
   - **Context:** the problem and the constraints (rules from `CLAUDE.md`, the current code)
   - **Options:** two or three real options, each with its cost and what it makes harder later
   - **Decision:** the option chosen and the main reason
   - **Consequences:** what changes, what must now be kept true, and how CI or tests enforce it
3. Do not invent a decision I have not made. If the choice is open, mark it as `Proposed` and say
   which option you recommend.
4. Link the ADR from the architecture note it belongs to, if there is one, and add its row to
   the table in `docs/adr/README.md`. If it replaces an earlier ADR, set that one's status to
   `Superseded by ADR-NNNN`; never rewrite an accepted ADR otherwise.
5. With `rag-local` available, use `history("<topic>")` to find when and why the code took its
   current shape, and cite those commits.
