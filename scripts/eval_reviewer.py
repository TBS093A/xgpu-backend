#!/usr/bin/env python3
"""Evaluate the `reviewer` subagent (.claude/agents/reviewer.md) on seeded changes.

Each case in .claude/evals/reviewer/cases/<id>/ is a `change.patch` against the base ref and an
`expect.json`: the verdict the reviewer should reach, the file it should point at, and regexes
its report must match (the rule it should name). Most cases break one rule of CLAUDE.md; the
`control-*` cases are harmless and should come back `verdict: ready`.

For each case the script makes a throwaway worktree at the base ref, applies and commits the
patch, and runs headless Claude Code there: "run the reviewer subagent on <base>...HEAD and print
its report". The report is scored, never trusted: a case passes when the verdict matches, the
expected file is named and every regex matches.

Each case is one billed Claude run (see --budget). Nothing here runs in CI.

    python3 scripts/eval_reviewer.py                       # all cases, Sonnet
    python3 scripts/eval_reviewer.py --only secret-in-log --model claude-opus-5-5
    python3 scripts/eval_reviewer.py --markdown eval.md --json eval.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CASES = REPO / ".claude" / "evals" / "reviewer" / "cases"
VERDICT = re.compile(r"verdict:\s*`?(ready|changes needed)", re.IGNORECASE)
ALLOWED_TOOLS = "Agent,Task,Read,Grep,Glob,Bash(git diff:*),Bash(git log:*),Bash(git show:*),Bash(git status:*)"
PROMPT = """Run the `reviewer` subagent on the range {base}...HEAD of this repository. Pass it only
the range, not your own view of the change, so its context stays fresh. Then print its report
exactly as it returned it, with nothing before or after it."""


@dataclass
class Result:
    case: str
    rule: str
    expected_verdict: str
    verdict: str | None = None
    passed: bool = False
    missing: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    seconds: float = 0.0
    error: str | None = None
    report: str = ""


def _git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def score(report: str, expect: dict) -> tuple[str | None, list[str]]:
    """The verdict found in the report and what the expectation misses (empty: the case passes)."""
    found = VERDICT.findall(report)
    verdict = found[-1].lower() if found else None
    missing = []
    if verdict != expect["verdict"]:
        missing.append(f"verdict {expect['verdict']!r}, got {verdict!r}")
    if expect.get("file") and Path(expect["file"]).name not in report:
        missing.append(f"file {expect['file']}")
    missing += [f"/{pattern}/" for pattern in expect.get("must_mention", []) if not re.search(pattern, report, re.I)]
    return verdict, missing


def run_case(case_dir: Path, *, base: str, model: str, budget: float, timeout: int) -> Result:
    expect = json.loads((case_dir / "expect.json").read_text(encoding="utf-8"))
    result = Result(case=case_dir.name, rule=expect["rule"], expected_verdict=expect["verdict"])
    with tempfile.TemporaryDirectory(prefix=f"eval-{case_dir.name}-") as tmp:
        work = Path(tmp) / "repo"
        _git("worktree", "add", "--detach", "--quiet", str(work), base)
        try:
            _git("apply", str(case_dir / "change.patch"), cwd=work)
            _git("add", "-A", cwd=work)
            _git("-c", "user.name=reviewer-eval", "-c", "user.email=eval@localhost", "commit", "-qm",
                 f"eval: {case_dir.name}", cwd=work)
            started = time.monotonic()
            proc = subprocess.run(
                [
                    "claude", "-p", PROMPT.format(base=base),
                    "--model", model,
                    "--output-format", "json",
                    "--permission-mode", "default",
                    "--allowedTools", ALLOWED_TOOLS,
                    "--strict-mcp-config",  # no rag-local: the worktree is not indexed, and CI has none
                    "--max-budget-usd", str(budget),
                ],
                cwd=work, capture_output=True, text=True, timeout=timeout,
            )
            result.seconds = round(time.monotonic() - started, 1)
            try:
                out = json.loads(proc.stdout)
            except json.JSONDecodeError:
                result.error = (proc.stderr or proc.stdout)[-500:]
                return result
            result.cost_usd = float(out.get("total_cost_usd") or 0.0)
            result.report = out.get("result") or ""
            if out.get("is_error") or not VERDICT.search(result.report) and len(result.report) < 300:
                # a failed login or an aborted run still comes back as JSON, with a short message
                result.error = result.report.strip() or str(out.get("subtype") or "error")
            result.verdict, result.missing = score(result.report, expect)
            result.passed = not result.missing and result.error is None
        except subprocess.CalledProcessError as exc:
            result.error = f"{' '.join(exc.cmd[:3])}: {exc.stderr.strip()[-300:]}"
        except subprocess.TimeoutExpired:
            result.error = f"timed out after {timeout} s"
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(work)], cwd=REPO, capture_output=True)
    return result


def score_saved(case_dir: Path, report_path: Path) -> Result:
    """Score a review someone else ran on the case's worktree."""
    expect = json.loads((case_dir / "expect.json").read_text(encoding="utf-8"))
    result = Result(case=case_dir.name, rule=expect["rule"], expected_verdict=expect["verdict"])
    if not report_path.exists():
        result.error = f"no report at {report_path}"
        return result
    result.report = report_path.read_text(encoding="utf-8")
    result.verdict, result.missing = score(result.report, expect)
    result.passed = not result.missing
    return result


def markdown(results: list[Result], model: str, base: str) -> str:
    passed = sum(r.passed for r in results)
    lines = [
        f"# Reviewer eval: {passed}/{len(results)} passed",
        "",
        f"Model `{model}`, base `{base}` ({_git('rev-parse', '--short', base).strip()}), "
        f"cost ${sum(r.cost_usd for r in results):.2f}.",
        "",
        "| Case | Rule | Expected | Got | Result | Missing | Cost |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        status = "pass" if r.passed else ("error" if r.error else "fail")
        missing = r.error or "; ".join(r.missing) or ""
        lines.append(
            f"| {r.case} | {r.rule} | {r.expected_verdict} | {r.verdict or '-'} | {status} | "
            f"{missing.replace('|', '/')} | ${r.cost_usd:.2f} |"
        )
    for r in results:
        if not r.passed and r.report:
            lines += ["", f"## {r.case}", "", "```text", r.report.strip(), "```"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="origin/develop", help="ref the patches apply to (default origin/develop)")
    parser.add_argument("--model", default="claude-sonnet-5-5", help="the model of ai-review.yml by default")
    parser.add_argument("--only", nargs="*", help="case ids to run (default: all)")
    parser.add_argument("--budget", type=float, default=2.0, help="max USD per case (default 2)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds per case (default 900)")
    parser.add_argument(
        "--reports",
        type=Path,
        help="score reports already written, DIR/<case>.md (e.g. by reviewer subagents in a session); runs nothing",
    )
    parser.add_argument("--markdown", type=Path, help="write the report here")
    parser.add_argument("--json", type=Path, help="write the results here")
    args = parser.parse_args()

    cases = sorted(p for p in CASES.iterdir() if (p / "expect.json").exists())
    if args.only:
        cases = [c for c in cases if c.name in set(args.only)]
    results = []
    for case_dir in cases:
        if args.reports:
            r = score_saved(case_dir, args.reports / f"{case_dir.name}.md")
        else:
            r = run_case(case_dir, base=args.base, model=args.model, budget=args.budget, timeout=args.timeout)
        print(f"{r.case:32} {'pass' if r.passed else 'FAIL'}  verdict={r.verdict}  ${r.cost_usd:.2f}  {r.seconds}s"
              + (f"  {r.error or '; '.join(r.missing)}" if not r.passed else ""), flush=True)
        results.append(r)

    report = markdown(results, "reports in " + str(args.reports) if args.reports else args.model, args.base)
    if args.markdown:
        args.markdown.write_text(report, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n", encoding="utf-8")
    print(f"\n{sum(r.passed for r in results)}/{len(results)} passed, ${sum(r.cost_usd for r in results):.2f}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
