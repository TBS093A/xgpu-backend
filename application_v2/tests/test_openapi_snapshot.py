"""The committed openapi.json is the HTTP contract the frontend's CI checks its calls against.

Any change to a route, a parameter or a schema has to show up in that file, so it is visible in
the PR diff. When this test fails, regenerate the snapshot and review the diff:

    XGPU_UPDATE_OPENAPI=1 pytest tests/test_openapi_snapshot.py
"""

import difflib
import os

from xgpu.app import OPENAPI_SNAPSHOT, create_app, render_openapi


def test_openapi_snapshot_matches_the_app():
    current = render_openapi(create_app())
    if os.getenv("XGPU_UPDATE_OPENAPI") == "1":
        OPENAPI_SNAPSHOT.write_text(current, encoding="utf-8")

    committed = OPENAPI_SNAPSHOT.read_text(encoding="utf-8") if OPENAPI_SNAPSHOT.exists() else ""
    if committed != current:
        diff = difflib.unified_diff(
            committed.splitlines(), current.splitlines(), "openapi.json (committed)", "app", lineterm="", n=1
        )
        shown = "\n".join(list(diff)[:60])
        raise AssertionError(
            "openapi.json is out of date. Regenerate it with "
            "`XGPU_UPDATE_OPENAPI=1 pytest tests/test_openapi_snapshot.py` and review the diff:\n" + shown
        )


def test_render_openapi_is_deterministic():
    assert render_openapi(create_app()) == render_openapi(create_app())
