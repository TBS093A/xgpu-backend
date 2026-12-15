#!/usr/bin/env bash
# PostToolUse hook (Edit/Write): fast feedback on the Python file Claude just changed.
#
#   1. ruff on that file (the CI rule set, application_v2/ruff.toml)
#   2. the tests of its module (tests/test_<module>*.py, or the file itself when it is a test),
#      only when TEST_DATABASE_URL is set, because the suite needs PostgreSQL
#
# Exit 2 sends the output back to Claude as an error to fix. Anything that is not a Python file
# under application_v2/, or a missing tool, is skipped silently.
set -uo pipefail

file=$(jq -r '.tool_input.file_path // empty')
root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null)}"
app="$root/application_v2"

case "$file" in
  "$app"/*.py) ;;
  *) exit 0 ;;
esac
[ -f "$file" ] || exit 0
rel="${file#"$app"/}"

if command -v ruff >/dev/null 2>&1; then
  out=$(ruff check --quiet --config "$app/ruff.toml" "$file" 2>&1)
  rc=$?
  # 1 = lint findings in the file; 2 = ruff itself failed (e.g. a ruff older than the config):
  # that is not the edit's fault, so it only warns
  if [ "$rc" -eq 1 ]; then
    echo "ruff found problems in $rel:" >&2
    echo "$out" >&2
    exit 2
  elif [ "$rc" -ne 0 ]; then
    echo "after-edit hook: ruff could not run (exit $rc), lint skipped; CI uses ruff 0.17.6" >&2
  fi
fi

[ -n "${TEST_DATABASE_URL:-}" ] || exit 0
command -v pytest >/dev/null 2>&1 || exit 0

tests=()
case "$rel" in
  tests/test_*.py) tests=("$rel") ;;
  xgpu/*/*)
    module=$(echo "$rel" | cut -d/ -f2)
    for t in "$app"/tests/test_"$module"*.py; do
      [ -f "$t" ] && tests+=("${t#"$app"/}")
    done
    ;;
esac
[ "${#tests[@]}" -gt 0 ] || exit 0

if ! out=$(cd "$app" && timeout 170 pytest -x -q -p no:cacheprovider "${tests[@]}" 2>&1); then
  echo "tests for $rel failed (${tests[*]}):" >&2
  echo "$out" | tail -n 40 >&2
  exit 2
fi
exit 0
