"""Metric gates for retrieval and harness evaluation.

Gate syntax is a metric path, an operator, and a number, for example:

    passage_metrics.recall_at_k>=0.80
    latency_ms.p95_ms<=250
    tool_use.f1>=0.90

Paths are resolved against the evaluation result dictionary. A missing or
non-numeric metric fails closed so a renamed metric cannot silently disable a
release gate.
"""

import re
from typing import Any

_GATE_RE = re.compile(
    r"^\s*(?P<path>[A-Za-z_][A-Za-z0-9_.]*)\s*"
    r"(?P<operator>>=|<=|==|>|<)\s*"
    r"(?P<value>-?(?:\d+(?:\.\d*)?|\.\d+))\s*$"
)

_OPERATORS = {
    ">=": lambda actual, expected: actual >= expected,
    "<=": lambda actual, expected: actual <= expected,
    ">": lambda actual, expected: actual > expected,
    "<": lambda actual, expected: actual < expected,
    "==": lambda actual, expected: actual == expected,
}


def parse_gate(spec: str) -> dict[str, Any]:
    match = _GATE_RE.match(spec)
    if not match:
        raise ValueError(
            f"Invalid gate {spec!r}; expected METRIC OP NUMBER, e.g. "
            "'passage_metrics.recall_at_k>=0.8'"
        )
    return {
        "spec": spec,
        "path": match.group("path"),
        "operator": match.group("operator"),
        "value": float(match.group("value")),
    }


def resolve_metric(result: dict[str, Any], path: str) -> Any:
    current: Any = result
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def check_gates(result: dict[str, Any], specs: list[str]) -> dict[str, Any]:
    """Return a gate report and never raise for a failed metric."""
    checks = []
    for spec in specs:
        parsed = parse_gate(spec)
        actual = resolve_metric(result, parsed["path"])
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            checks.append(
                {
                    "spec": parsed["spec"],
                    "path": parsed["path"],
                    "operator": parsed["operator"],
                    "expected": parsed["value"],
                    "actual": actual,
                    "passed": False,
                    "reason": "metric missing or non-numeric",
                }
            )
            continue
        passed = bool(_OPERATORS[parsed["operator"]](float(actual), parsed["value"]))
        checks.append(
            {
                "spec": parsed["spec"],
                "path": parsed["path"],
                "operator": parsed["operator"],
                "expected": parsed["value"],
                "actual": actual,
                "passed": passed,
            }
        )
    return {
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
    }
