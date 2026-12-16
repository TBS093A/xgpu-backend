#!/usr/bin/env python3
"""Keeps a repository's copies of the shared CI scripts equal to TBS093A/xgpu-ci at one commit.

The scripts stay vendored (every CI job runs `python3 ci-gate.py ...` without fetching anything),
and `.github/ci-shared.lock` says which commit of xgpu-ci they come from:

  {"source": "TBS093A/xgpu-ci", "ref": "<40-char commit>", "files": {"ci-gate.py": "<sha256>", ...}}

  ci-shared.py verify            # CI: local files match the lock, and the lock matches xgpu-ci@ref
  ci-shared.py verify --offline  # only the first half (no network)
  ci-shared.py update <commit>   # take the files of xgpu-ci@<commit>, rewrite them and the lock

`verify` prints one line and exits 1 on any difference, so a copy edited in place (or a lock
edited to match it) fails CI instead of drifting. Change a script in xgpu-ci, then run `update`
in each repository.
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys
import urllib.request

LOCK = pathlib.Path(".github/ci-shared.lock")
SOURCE = "TBS093A/xgpu-ci"
FILES = ("ci-gate.py", "build-pr-comment.py", "ci-shared.py")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(source: str, ref: str, name: str) -> bytes:
    url = f"https://raw.githubusercontent.com/{source}/{ref}/{name}"
    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 (fixed https host)
        return response.read()


def verify(root: pathlib.Path, offline: bool, fetcher=fetch) -> list[str]:
    """Differences between the copies, the lock and xgpu-ci; empty when all agree."""
    lock_path = root / LOCK
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        source, ref, files = lock["source"], lock["ref"], lock["files"]
    except Exception as exc:
        return [f"{LOCK} unreadable: {exc}"]
    problems = []
    if not _COMMIT_RE.match(ref):
        problems.append(f"ref {ref!r} is not a full commit SHA")
    if set(files) != set(FILES):
        problems.append(f"lock lists {sorted(files)}, expected {sorted(FILES)}")
    for name, expected in sorted(files.items()):
        path = root / name
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif sha256(path.read_bytes()) != expected:
            problems.append(f"{name}: edited here (differs from the lock); change it in {source} instead")
    if offline or problems:
        return problems
    for name, expected in sorted(files.items()):
        try:
            upstream = sha256(fetcher(source, ref, name))
        except Exception as exc:
            problems.append(f"{name}: cannot fetch {source}@{ref[:8]} ({exc})")
            continue
        if upstream != expected:
            problems.append(f"{name}: the lock does not match {source}@{ref[:8]}")
    return problems


def update(root: pathlib.Path, ref: str, source: str = SOURCE, fetcher=fetch) -> dict:
    if not _COMMIT_RE.match(ref):
        raise SystemExit(f"give a full 40-char commit of {source}, not {ref!r}")
    contents = {name: fetcher(source, ref, name) for name in FILES}
    for name, data in contents.items():
        (root / name).write_bytes(data)
    lock = {"source": source, "ref": ref, "files": {name: sha256(data) for name, data in contents.items()}}
    (root / LOCK).parent.mkdir(parents=True, exist_ok=True)
    (root / LOCK).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--offline", action="store_true")
    p = sub.add_parser("update")
    p.add_argument("ref")
    args = parser.parse_args(argv)
    root = pathlib.Path.cwd()

    if args.cmd == "update":
        lock = update(root, args.ref)
        print(f"took {', '.join(lock['files'])} from {lock['source']}@{lock['ref'][:8]}")
        return 0
    problems = verify(root, args.offline)
    if problems:
        print(f"{len(problems)} difference(s) from xgpu-ci: " + "; ".join(problems))
        return 1
    ref = json.loads((root / LOCK).read_text(encoding="utf-8"))["ref"]
    print(f"{len(FILES)} scripts equal {SOURCE}@{ref[:8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
