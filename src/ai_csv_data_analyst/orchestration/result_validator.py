"""Deterministic Post-Execution Result Validator."""

from __future__ import annotations

import math
from typing import Any

from ai_csv_data_analyst.core.schemas import (
    AnalysisResult,
    ExecutionStatus,
    ValidationStatus,
)

_UNIT_INTERVAL_KEYS = {"p_value", "f_p_value", "probability", "roc_auc"}


def _validate_recursive(
    obj: Any,
    path: str,
    errors: list[str],
    checks: list[str],
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            child_path = f"{path}.{k}" if path else str(k)
            if k in _UNIT_INTERVAL_KEYS and v is not None:
                try:
                    fval = float(v)
                    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
                        errors.append(f"Output '{child_path}'={v} is outside valid [0, 1] range.")
                    else:
                        checks.append(f"{k}_in_unit_interval")
                except (TypeError, ValueError):
                    errors.append(f"Output '{child_path}'={v} is not a valid finite number.")
            elif "confidence_interval" in k and isinstance(v, (list, tuple)) and len(v) == 2:
                try:
                    lo, hi = float(v[0]), float(v[1])
                    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                        errors.append(f"Invalid confidence interval '{child_path}': {v}.")
                    else:
                        checks.append("confidence_interval_consistent")
                except (TypeError, ValueError):
                    errors.append(f"Non-numeric confidence interval '{child_path}': {v}.")
            else:
                _validate_recursive(v, child_path, errors, checks)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _validate_recursive(item, f"{path}[{idx}]", errors, checks)
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"Non-finite output '{path}': {obj}.")


def validate_analysis_result(result: AnalysisResult) -> AnalysisResult:
    """
    Validate numerical consistency, nested p-values/probabilities, CIs,
    and sample size on an AnalysisResult. Updates `result.validation` and
    downgrades `result.status` to FAILED if validation is INVALID.
    """
    errors: list[str] = list(result.validation.errors)
    warnings: list[str] = list(result.validation.warnings)
    checks: list[str] = list(result.validation.checks_passed)

    if result.status == ExecutionStatus.FAILED:
        result.validation.status = ValidationStatus.INVALID
        result.validation.calculation_valid = False
        result.validation.method_applicable = False
        return result

    if result.sample_size < 0:
        errors.append(f"Invalid negative sample_size: {result.sample_size}.")
    else:
        checks.append("non_negative_sample_size")

    _validate_recursive(result.outputs, "", errors, checks)
    _validate_recursive(result.assumption_diagnostics, "assumption_diagnostics", errors, checks)

    result.validation.errors = sorted(set(errors))
    result.validation.warnings = sorted(set(warnings))
    result.validation.checks_passed = sorted(set(checks))
    result.validation.calculation_valid = len(result.validation.errors) == 0

    if result.validation.errors:
        result.validation.status = ValidationStatus.INVALID
        result.status = ExecutionStatus.FAILED
        result.errors = sorted(set(list(result.errors) + result.validation.errors))
    elif result.validation.warnings:
        result.validation.status = ValidationStatus.VALID_WITH_WARNINGS
    else:
        result.validation.status = ValidationStatus.VALID

    return result
