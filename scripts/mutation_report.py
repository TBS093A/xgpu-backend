#!/usr/bin/env python3
"""Summarise a `mutmut run` as a score per module and the diff of every surviving mutant.

Run from application_v2/ after `mutmut run` (it reads mutmut's results through the mutmut CLI):

  python ../scripts/mutation_report.py --markdown report.md --json report.json

Score = killed / (killed + survived + no tests). Timeouts count as killed (the mutant broke the code badly
enough to hang it); mutants with no test reaching them count as survivors, since no test checks
that code. Exits 0 either way: this is a report, not a gate.
"""

import argparse
import collections
import json
import re
import subprocess
import sys

KILLED = {"killed", "timeout"}
SURVIVED = {"survived", "no tests"}
_NAME_RE = re.compile(r"^\s*(?P<name>\S+): (?P<status>.+)$")
_MODULE_RE = re.compile(r"^(?P<module>.+?)\.x(?:_|ǁ)")
_MUTANT_SUFFIX_RE = re.compile(r"__mutmut_\d+$")


def mutmut(*args: str) -> str:
    return subprocess.run([sys.executable, "-m", "mutmut", *args], capture_output=True, text=True, check=True).stdout


def collect() -> dict[str, dict[str, list[str]]]:
    """{module: {status: [mutant names]}}."""
    by_module: dict[str, dict[str, list[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in mutmut("results", "--all", "true").splitlines():
        m = _NAME_RE.match(line)
        if not m:
            continue
        module = _MODULE_RE.match(m["name"])
        by_module[module["module"] if module else "?"][m["status"].strip()].append(m["name"])
    return by_module


def score(statuses: dict[str, list[str]]) -> tuple[int, int, float | None]:
    killed = sum(len(v) for k, v in statuses.items() if k in KILLED)
    survived = sum(len(v) for k, v in statuses.items() if k in SURVIVED)
    return killed, survived, (100.0 * killed / (killed + survived)) if killed + survived else None


def diff_of(name: str) -> str:
    text = mutmut("show", name)
    return "\n".join(line for line in text.splitlines() if line.startswith(("-", "+")) and not line.startswith(("---", "+++")))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown", required=True)
    parser.add_argument("--json", required=True)
    parser.add_argument("--max-diffs", type=int, default=200)
    args = parser.parse_args()

    try:
        by_module = collect()
    except subprocess.CalledProcessError as exc:
        open(args.markdown, "w", encoding="utf-8").write(f"### Mutation testing\n\nNo results: {exc.stderr[-500:]}\n")
        return 0

    report = {}
    lines = [
        "### Mutation testing of the rule modules",
        "",
        "| Module | Killed | Survived | No tests | Score |",
        "|---|---|---|---|---|",
    ]
    total_k = total_s = 0
    for module in sorted(by_module):
        statuses = by_module[module]
        k, s, pct = score(statuses)
        total_k, total_s = total_k + k, total_s + s
        report[module] = {"killed": k, "survived": s, "score": pct, "statuses": {st: len(v) for st, v in statuses.items()}}
        not_reached = len(statuses.get("no tests", []))
        shown = "-" if pct is None else f"{pct:.0f}%"
        lines.append(f"| `{module}` | {k} | {s - not_reached} | {not_reached} | {shown} |")
    if total_k + total_s:
        not_reached = sum(len(st.get("no tests", [])) for st in by_module.values())
        total_pct = 100.0 * total_k / (total_k + total_s)
        lines.append(f"| **all** | {total_k} | {total_s - not_reached} | {not_reached} | **{total_pct:.0f}%** |")

    # Code that no selected test runs: list the functions, not every mutant in them.
    unreached = collections.Counter(
        _MUTANT_SUFFIX_RE.sub("", n) for module in sorted(by_module) for n in by_module[module].get("no tests", [])
    )
    if unreached:
        lines += ["", "#### Not reached by the selected tests (add a test, or the test file to setup.cfg)", ""]
        lines += [f"- `{fn}`: {count} mutants" for fn, count in sorted(unreached.items())]

    survivors = [n for module in sorted(by_module) for n in by_module[module].get("survived", [])]
    report_survivors = []
    if survivors:
        lines += ["", f"#### Survivors ({len(survivors)}): a change no test notices", ""]
        for name in survivors[: args.max_diffs]:
            diff = diff_of(name)
            report_survivors.append({"name": name, "diff": diff})
            lines += [f"<details><summary><code>{name}</code></summary>", "", "```diff", diff, "```", "</details>"]
        if len(survivors) > args.max_diffs:
            lines.append(f"\n…and {len(survivors) - args.max_diffs} more (see the JSON artifact).")

    with open(args.markdown, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(
            {"modules": report, "survivors": report_survivors or survivors, "not_reached": dict(unreached)},
            fh,
            indent=1,
            ensure_ascii=False,
        )
    print("\n".join(lines[: 5 + len(report)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
