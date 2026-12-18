"""Every test file of a mutated rule module runs under mutmut.

mutmut runs only the test files listed in setup.cfg. A new test file for a rule module that is
left off that list kills no mutants, and the weekly report keeps showing survivors it would kill.
"""

from __future__ import annotations

import configparser
import re
from pathlib import Path

APP = Path(__file__).resolve().parent.parent

# Its status enums are imported by scenario tests everywhere; the files that pin the transitions
# themselves are listed by hand.
IMPORTED_EVERYWHERE = {"xgpu.jobs.domain"}


def _mutmut_config() -> tuple[list[str], set[str]]:
    cfg = configparser.ConfigParser()
    cfg.read(APP / "setup.cfg")
    section = cfg["mutmut"]
    modules = [path.removesuffix(".py").replace("/", ".") for path in section["only_mutate"].split()]
    selected = set(section["pytest_add_cli_args_test_selection"].split())
    return modules, selected


def test_every_test_file_that_imports_a_mutated_module_is_in_mutmuts_selection():
    modules, selected = _mutmut_config()
    watched = [m for m in modules if m not in IMPORTED_EVERYWHERE]
    missing = []
    for test in sorted((APP / "tests").glob("test_*.py")):
        text = test.read_text(encoding="utf-8")
        if any(re.search(rf"\b{re.escape(m)}\b", text) for m in watched) and f"tests/{test.name}" not in selected:
            missing.append(f"tests/{test.name}")
    assert missing == [], f"add to pytest_add_cli_args_test_selection in setup.cfg: {missing}"


def test_every_file_in_mutmuts_selection_exists():
    _modules, selected = _mutmut_config()
    assert sorted(t for t in selected if not (APP / t).is_file()) == []
