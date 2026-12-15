---
description: Review the current diff with the reviewer subagent (fresh context) against CLAUDE.md
argument-hint: "[git range or PR number, default: origin/develop...HEAD plus uncommitted work]"
---

Run the `reviewer` subagent on $ARGUMENTS (when empty: `origin/develop...HEAD` plus uncommitted
changes). Pass it only the range, not your own view of the change, so its context stays fresh.

When it returns, verify each finding against the code yourself. Then show me the confirmed ones
with `path:line` and drop the ones that do not hold. Do not fix anything until I say which ones
to fix.
