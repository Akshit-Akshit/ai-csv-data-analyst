"""Metric-Specific Numerical Correctness Validator."""
from __future__ import annotations

import math
from typing import Any


def validate_numerical_against_oracle(
    actual_findings: dict[str, Any],
    oracle_refs: dict[str, Any],
    tolerances: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Compare actual numerical outputs against independent oracle values with abs/rel tolerances."""
    if not oracle_refs:
        return {"applicable": False, "passed": True, "checks": []}

    checks: list[dict[str, Any]] = []
    all_passed = True

    for metric, expected in oracle_refs.items():
        if expected is None or isinstance(expected, str):
            continue
        actual = actual_findings.get(metric)
        tol = tolerances.get(metric, {"abs": 1e-2, "rel": 1e-2})
        abs_tol = float(tol.get("abs", 1e-2))
        rel_tol = float(tol.get("rel", 1e-2))

        if actual is None:
            checks.append({
                "metric": metric,
                "expected": expected,
                "actual": None,
                "abs_error": None,
                "rel_error": None,
                "allowed_abs": abs_tol,
                "allowed_rel": rel_tol,
                "passed": False,
            })
            all_passed = False
            continue

        try:
            exp_f = float(expected)
            act_f = float(actual)
            if not (math.isfinite(exp_f) and math.isfinite(act_f)):
                raise ValueError("non-finite")
            abs_err = abs(act_f - exp_f)
            rel_err = abs_err / max(abs(exp_f), 1e-12)
            ok = (abs_err <= abs_tol) or (rel_err <= rel_tol)
        except (TypeError, ValueError):
            abs_err = None
            rel_err = None
            ok = False

        if not ok:
            all_passed = False

        checks.append({
            "metric": metric,
            "expected": expected,
            "actual": actual,
            "abs_error": round(abs_err, 6) if abs_err is not None else None,
            "rel_error": round(rel_err, 6) if rel_err is not None else None,
            "allowed_abs": abs_tol,
            "allowed_rel": rel_tol,
            "passed": ok,
        })

    return {"applicable": True, "passed": all_passed, "checks": checks}
