#!/usr/bin/env python3
"""Builds the PR comment body (JSON on stdout) from gate-results.json, which ci-gate.py fills in
as each job runs. Never fails the build itself.

Source: TBS093A/xgpu-ci. Every xgpu repository vendors this file byte for byte (ci-shared.lock);
what differs per repository is only its list of rows, in .github/ci-gates.json:

  {
    "gates":    [["secrets", "Secret scan (gitleaks)"], ...],   # rows of the pre-merge table
    "delivery": [["push", "Push image"], ...],                  # rows of the release table
    "optional": ["lint", "push", ...]                           # shown when present, never "missing"
  }

Env: COMMIT_SHA, CI_MODE ("gate" on pre-merge/post-merge, "delivery" on the merged PR after a
release), BUILD_RESULT, BUILD_NUMBER, BUILD_URL, CI_GATES_FILE (default .github/ci-gates.json).
A required row missing from gate-results.json is "not run": an earlier job failed, or the step
was skipped.
"""
import json
import os

# Used when a repository has no .github/ci-gates.json yet; the comment then says so.
DEFAULT_CONFIG = {
    "gates": [
        ["secrets", "Secret scan (gitleaks)"],
        ["ci-policy", "CI trust & SHA-pin policy"],
        ["shared-ci", "Shared CI scripts (xgpu-ci)"],
        ["lint", "Lint"],
        ["unit-tests", "Tests"],
        ["tests", "Build & bundle / smoke test"],
        ["semgrep", "SAST (Semgrep)"],
        ["iac", "IaC scan (Trivy config)"],
        ["sca-fs", "SCA dependencies (Trivy fs)"],
        ["sca-image", "Image scan (Trivy image)"],
    ],
    "delivery": [
        ["promote", "Promote develop -> master"],
        ["push", "Publish artifacts / image"],
        ["tag", "Release tag & GitHub Release"],
        ["deploy", "Deploy"],
    ],
    "optional": [
        "lint", "unit-tests", "tests", "semgrep", "iac", "sca-fs", "sca-image", "ci-policy", "shared-ci",
        "push", "deploy",
    ],
}


def load_config(path):
    """The repository's rows, or the defaults plus a note when its file is missing or broken."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return (
            [tuple(row) for row in data["gates"]],
            [tuple(row) for row in data.get("delivery", [])],
            set(data.get("optional", [])),
            None,
        )
    except Exception as exc:  # the comment must still render
        note = f"⚠️ `{path}` unreadable ({type(exc).__name__}): generic rows shown"
        return (
            [tuple(row) for row in DEFAULT_CONFIG["gates"]],
            [tuple(row) for row in DEFAULT_CONFIG["delivery"]],
            set(DEFAULT_CONFIG["optional"]),
            note,
        )


def load_results(path="gate-results.json"):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def rows(checks, results, optional):
    out = []
    for key, label in checks:
        gate = results.get(key)
        if gate is None and key in optional:
            continue
        if gate is None:
            out.append(f"| {label} | ⏭️ _not run_ | |")
        else:
            icon = "✅ pass" if gate["passed"] else "❌ **FAIL**"
            out.append(f"| {label} | {icon} | {gate['detail']} |")
    return out


def render(env, results, config):
    gates, delivery, optional, note = config
    mode = env.get("CI_MODE", "gate")
    build_result = env.get("BUILD_RESULT", "")
    commit = env.get("COMMIT_SHA", "")[:8]
    build_number = env.get("BUILD_NUMBER", "?")
    build_url = env.get("BUILD_URL", "")

    checks = delivery if mode == "delivery" else gates
    failed = any(not results[k]["passed"] for k, _ in checks if k in results) or build_result in (
        "FAILURE",
        "ABORTED",
    )
    # No results at all is never "passed": every job may have died before recording anything.
    complete = bool(results) and all(k in results for k, _ in checks if k not in optional)
    what = "Release" if mode == "delivery" else "PRE-MERGE gate"
    if failed:
        verdict = f"❌ {what} failed" + (" - do not merge" if mode == "gate" else "")
    elif complete:
        verdict = "✅ Released" if mode == "delivery" else "✅ PRE-MERGE gate passed"
    else:
        verdict = f"⚠️ {what} incomplete - see the run log"

    header = "| Step | Result | Details |" if mode == "delivery" else "| Check | Result | Details |"
    lines = [f"### {verdict} for `{commit}`", "", header, "|---|---|---|", *rows(checks, results, optional)]
    if note:
        lines += ["", note]
    lines += ["", f"[Run #{build_number}]({build_url})"]
    return "\n".join(lines)


def main():
    config = load_config(os.environ.get("CI_GATES_FILE", ".github/ci-gates.json"))
    print(json.dumps({"body": render(os.environ, load_results(), config)}))


if __name__ == "__main__":
    main()
