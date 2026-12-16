#!/usr/bin/env python3
"""Validate plugin manifests with this Core's contract code, alone and as one installable set.

The plugin repositories validate their own manifest against Core ``develop`` in their CI. This is
the other direction: a Core change (a ``CORE_API_VERSION`` bump, a stricter schema, a duplicate
operation name) that would break the plugins users already run fails Core's pull request, not the
next install.

    scripts/check_plugin_manifests.py <manifest.json> [<manifest.json> ...]

CI (``plugin-manifests`` job of pre-merge.yml) passes the ``plugin.manifest.json`` of the latest
release of each plugin repository. Exits 1 with every issue listed when any check fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application_v2"))

from xgpu.plugins.contract import CORE_API_VERSION  # noqa: E402
from xgpu.plugins.validation import (  # noqa: E402
    PluginContractError,
    load_manifest_file,
    validate_manifest,
    validate_manifest_set,
)


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2

    failed = False
    manifests = []
    for path in paths:
        try:
            manifest = load_manifest_file(path)
        except (PluginContractError, ValueError) as exc:
            print(f"FAIL {path}: does not parse: {exc}")
            failed = True
            continue
        issues = validate_manifest(manifest, core_api_version=CORE_API_VERSION)
        status = "FAIL" if issues else "ok  "
        print(f"{status} {manifest.id} {manifest.version} (core_api_range {manifest.core_api_range})")
        for issue in issues:
            print(f"       {issue.code.value}: {issue.message}")
        failed |= bool(issues)
        manifests.append(manifest)

    if manifests and not failed:
        try:
            order = validate_manifest_set(manifests, core_api_version=CORE_API_VERSION)
            print(f"ok   install order: {' -> '.join(order)}")
        except PluginContractError as exc:
            print(f"FAIL the set does not install together: {exc}")
            failed = True

    print(f"Core API {CORE_API_VERSION}: {'FAILED' if failed else 'all manifests accepted'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
