"""Pure domain Evaluation Gate evaluator for Model Registry stage promotions.

Zero framework/ORM dependencies so promotion governance rules are deterministic,
reusable across API/UI/MCP, and straightforward to unit-test.
"""

from __future__ import annotations

import math
from typing import Any

_BOOL_RULES = frozenset({"require_succeeded_run"})
_MIN_RULES: dict[str, tuple[str, tuple[str, ...], str]] = {
    "min_tokens_per_second": (
        "Min Throughput",
        ("cluster_tokens_per_second", "avg_tokens_per_second", "tokens_per_second"),
        "tok/s",
    ),
    "min_decode_tokens_per_second": (
        "Min Decode Speed",
        ("avg_decode_tokens_per_second", "decode_tokens_per_second"),
        "tok/s",
    ),
}
_MAX_RULES: dict[str, tuple[str, tuple[str, ...], str]] = {
    "max_error_rate": ("Max Error Rate", ("error_rate",), ""),
    "max_latency_p95_ms": ("Max Latency (p95)", ("latency_p95_ms", "latency_p50_ms"), "ms"),
    "max_ttft_p50_ms": ("Max TTFT (p50)", ("ttft_p50_ms", "ttft_ms"), "ms"),
    "max_eval_loss": ("Max Eval Loss", ("eval_loss", "loss"), ""),
}
ALLOWED_GATE_RULE_KEYS = _BOOL_RULES | frozenset(_MIN_RULES) | frozenset(_MAX_RULES)
DEFAULT_EVAL_GATE_RULES: dict[str, Any] = {
    "require_succeeded_run": True,
    "max_error_rate": 0.05,
}
_PASSING_STATUSES = frozenset({"SUCCEEDED", "COMPLETED"})


def normalize_eval_gate_rules(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize operator-supplied evaluation gate rules."""
    if not raw:
        return {}
    cleaned: dict[str, Any] = {}
    for key, val in raw.items():
        if key not in ALLOWED_GATE_RULE_KEYS:
            allowed = ", ".join(sorted(ALLOWED_GATE_RULE_KEYS))
            raise ValueError(f"Unknown eval_gate_rules key {key!r}; allowed: {allowed}")
        if val is None or val == "":
            continue
        if key in _BOOL_RULES:
            cleaned[key] = bool(val)
            continue
        num = float(val)
        if not math.isfinite(num) or num < 0:
            raise ValueError(f"eval_gate_rules[{key!r}] must be a non-negative finite number")
        if key == "max_error_rate" and num > 1.0:
            raise ValueError("eval_gate_rules['max_error_rate'] must be between 0.0 and 1.0")
        cleaned[key] = round(num, 6)
    return cleaned


def _first_metric(metrics: dict[str, Any], candidates: tuple[str, ...]) -> tuple[str | None, float | None]:
    for key in candidates:
        raw = metrics.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
            return key, float(raw)
    return None, None


def _check_run_status(
    *,
    source_run_status: str | None,
    metrics: dict[str, Any],
    checks: list[dict[str, Any]],
    violations: list[str],
) -> None:
    status_ok = source_run_status in _PASSING_STATUSES and len(metrics) > 0
    actual = f"{source_run_status} ({len(metrics)} metrics)" if source_run_status else "no source run"
    checks.append(
        {
            "rule": "require_succeeded_run",
            "label": "Passing Source Run",
            "passed": status_ok,
            "expected": "SUCCEEDED with metrics",
            "actual": actual,
        }
    )
    if not status_ok:
        violations.append(f"Passing source run with recorded metrics required (got {actual})")


def _check_threshold(
    *,
    rule: str,
    label: str,
    threshold: float,
    unit: str,
    candidates: tuple[str, ...],
    metrics: dict[str, Any],
    is_min: bool,
    checks: list[dict[str, Any]],
    violations: list[str],
) -> None:
    op = ">=" if is_min else "<="
    suffix = f" {unit}" if unit else ""
    found_key, actual = _first_metric(metrics, candidates)
    if actual is None:
        # Missing error_rate defaults to 0.0 when a training run only logs loss; other thresholds require the metric.
        if rule == "max_error_rate" and metrics:
            actual = 0.0
        else:
            checks.append(
                {
                    "rule": rule,
                    "label": label,
                    "passed": False,
                    "expected": f"{op} {threshold}{suffix}",
                    "actual": "missing",
                }
            )
            violations.append(f"{label} {op} {threshold}{suffix} failed (metric not recorded)")
            return
    ok = actual >= threshold if is_min else actual <= threshold
    actual_fmt = f"{actual:.4g}{suffix}"
    checks.append(
        {
            "rule": rule,
            "label": label,
            "passed": ok,
            "expected": f"{op} {threshold}{suffix}",
            "actual": actual_fmt,
            "metric": found_key or candidates[0],
        }
    )
    if not ok:
        violations.append(f"{label} {op} {threshold}{suffix} failed (got {actual_fmt})")


def evaluate_promotion_gate(
    *,
    require_eval_gate: bool,
    rules: dict[str, Any] | None,
    source_run_status: str | None,
    summary_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate a ModelVersion's source run & metrics against its ModelFamily's promotion policy."""
    effective_rules = {**DEFAULT_EVAL_GATE_RULES, **(rules or {})}
    metrics = dict(summary_metrics or {})
    checks: list[dict[str, Any]] = []
    violations: list[str] = []

    if effective_rules.get("require_succeeded_run", True):
        _check_run_status(
            source_run_status=source_run_status,
            metrics=metrics,
            checks=checks,
            violations=violations,
        )

    for rule, (label, candidates, unit) in _MIN_RULES.items():
        if rule in effective_rules and effective_rules[rule] is not None:
            _check_threshold(
                rule=rule,
                label=label,
                threshold=float(effective_rules[rule]),
                unit=unit,
                candidates=candidates,
                metrics=metrics,
                is_min=True,
                checks=checks,
                violations=violations,
            )

    for rule, (label, candidates, unit) in _MAX_RULES.items():
        if rule in effective_rules and effective_rules[rule] is not None:
            _check_threshold(
                rule=rule,
                label=label,
                threshold=float(effective_rules[rule]),
                unit=unit,
                candidates=candidates,
                metrics=metrics,
                is_min=False,
                checks=checks,
                violations=violations,
            )

    return {
        "enforced": bool(require_eval_gate),
        "passed": len(violations) == 0,
        "rules": effective_rules,
        "checks": checks,
        "violations": violations,
    }
