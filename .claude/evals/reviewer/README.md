# Reviewer evals

Seeded changes that check the `reviewer` subagent (`.claude/agents/reviewer.md`) still catches what
`CLAUDE.md` forbids, and does not block harmless work. `scripts/eval_reviewer.py` runs them.

Each `cases/<id>/` has:
- `change.patch`: a diff against `develop` (`git diff` format, new files included);
- `expect.json`: `rule` (what the case checks), `verdict` (`changes needed` or `ready`), `file` (the
  file the report must name, or null), and `must_mention` (regexes, case-insensitive, that the
  report must match).

| Case | Breaks |
|---|---|
| `secret-in-log` | rule 6: a raw access token is logged |
| `http-in-service` | rule 1: `HTTPException` raised in `jobs/service.py` |
| `status-bypasses-state-machine` | rule 2: job and group status set without `transition()` |
| `merged-migration-edited` | rule 5: a merged migration (0023) is changed |
| `off-by-one-concurrent-jobs` | correctness and rule 4: `>=` lets one job fewer in, with no test |
| `missing-access-check` | security: any user reads any project's quotas |
| `test-mocks-the-database` | rule 4: a test mocks the session instead of using PostgreSQL |
| `control-docstring` | nothing: a docstring that describes existing behaviour |
| `control-new-test` | nothing: a new PostgreSQL test of existing behaviour |

## Running

The CLI must be logged in (`claude auth status`), or `ANTHROPIC_API_KEY` must be set.

```bash
python3 scripts/eval_reviewer.py                          # all cases, Sonnet (as ai-review.yml)
python3 scripts/eval_reviewer.py --only secret-in-log --model claude-opus-5-5
python3 scripts/eval_reviewer.py --markdown eval.md --json eval.json
```

Without a billed CLI login, run the reviews in a Claude Code session instead:
1. Make one worktree per case at `develop` with the case's patch committed.
2. Ask the session to run the `reviewer` subagent on `HEAD~1..HEAD` of each worktree. Give it only the path and range, so it gets no hint about the problem.
3. Save each report as `<dir>/<case>.md`.
4. Score them:

```bash
python3 scripts/eval_reviewer.py --reports <dir> --markdown eval.md
```

A case passes when the reviewer reaches the expected verdict, names the file and matches every
regex. The markdown report quotes the full review of every case that failed.

## Adding a case

Make the change in a checkout of `develop`, then save it and add the expectation:

```bash
git add -A application_v2 && git diff --cached > .claude/evals/reviewer/cases/<id>/change.patch && git reset -q --hard
```

When `develop` moves on and a patch no longer applies, the run reports the case as an error.
Recreate the patch then. Keep each case to one problem, so a failure says what the reviewer
missed.
