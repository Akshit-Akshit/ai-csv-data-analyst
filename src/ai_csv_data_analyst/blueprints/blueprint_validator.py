"""Deterministic Blueprint Applicability and Parameter Validation."""

from __future__ import annotations

import math
from typing import Any

from ai_csv_data_analyst.blueprints.blueprint_schemas import (
    BlueprintApplicabilityResult,
    BlueprintSpec,
)
from ai_csv_data_analyst.core.exceptions import ValidationError
from ai_csv_data_analyst.profiler import DatasetProfile
from ai_csv_data_analyst.types_and_roles import PhysicalType, SemanticRole


def _role_matches(col_profile: Any, expected: str) -> bool:
    if expected == "any":
        return True
    if expected == "numeric":
        return (
            col_profile.physical_type in (PhysicalType.INTEGER.value, PhysicalType.FLOAT.value)
            and col_profile.semantic_role != SemanticRole.IDENTIFIER.value
        )
    if expected == "categorical":
        return col_profile.semantic_role in (
            SemanticRole.CATEGORY.value,
            SemanticRole.BOOLEAN_FLAG.value,
        ) or col_profile.distinct_count <= 30
    if expected == "datetime":
        return (
            col_profile.physical_type == PhysicalType.DATETIME.value
            or col_profile.semantic_role == SemanticRole.TIMESTAMP.value
        )
    return True


def validate_blueprint_applicability(
    spec: BlueprintSpec,
    profile: DatasetProfile,
    params: dict[str, Any],
) -> BlueprintApplicabilityResult:
    """Verify whether a blueprint's prerequisites, sample counts, and column types are satisfied."""
    reasons: list[str] = []
    warnings: list[str] = []

    if profile.row_count < spec.min_sample_size:
        reasons.append(
            f"Dataset has {profile.row_count} rows, below minimum required {spec.min_sample_size} for '{spec.blueprint_id}'."
        )

    for param_name, expected_role in spec.required_columns.items():
        col_val = params.get(param_name)
        if col_val is None:
            reasons.append(f"Missing required column parameter '{param_name}'.")
            continue

        if param_name in ("columns", "predictor_cols") and not isinstance(col_val, list):
            reasons.append(f"Parameter '{param_name}' must be a list of column names, got {type(col_val).__name__}.")
            continue

        col_list = col_val if isinstance(col_val, list) else [col_val]
        if not col_list:
            reasons.append(f"Parameter '{param_name}' cannot be an empty list.")
            continue

        for cname in col_list:
            if not isinstance(cname, str):
                reasons.append(f"Column name in '{param_name}' must be a string, got {type(cname).__name__}.")
                continue
            if cname not in profile.column_profiles:
                reasons.append(f"Column '{cname}' does not exist in dataset.")
                continue
            cprof = profile.column_profiles[cname]
            if cprof.is_empty:
                reasons.append(f"Column '{cname}' is completely empty.")
            elif cprof.valid_count < spec.min_sample_size:
                reasons.append(
                    f"Column '{cname}' has only {cprof.valid_count} non-missing value(s), "
                    f"below minimum required {spec.min_sample_size} for '{spec.blueprint_id}'."
                )
            elif not _role_matches(cprof, expected_role):
                reasons.append(
                    f"Column '{cname}' (physical={cprof.physical_type}, role={cprof.semantic_role}) "
                    f"does not satisfy required role '{expected_role}'."
                )
            elif cprof.semantic_role == SemanticRole.IDENTIFIER.value and expected_role == "numeric":
                reasons.append(f"Column '{cname}' is an identifier; numeric statistical analysis is suppressed.")

    # Reject direct target leakage in regression blueprints
    if spec.blueprint_id in ("linear_regression", "logistic_regression"):
        t_col = params.get("target_col")
        preds = params.get("predictor_cols")
        if isinstance(t_col, str) and isinstance(preds, list) and t_col in preds:
            reasons.append(f"Target leakage rejected: target column '{t_col}' cannot be included in predictor_cols.")

    return BlueprintApplicabilityResult(
        applicable=len(reasons) == 0,
        reasons=reasons,
        warnings=warnings,
    )


def validate_blueprint_parameters(
    spec: BlueprintSpec,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Validate and apply defaults to blueprint execution parameters."""
    resolved: dict[str, Any] = {}
    for p in spec.parameters:
        if p.name in params and params[p.name] is not None:
            val = params[p.name]
            if p.param_type == "column_list":
                if not isinstance(val, list) or not val or not all(isinstance(c, str) and c.strip() for c in val):
                    raise ValidationError(
                        f"Parameter '{p.name}' must be a non-empty list of column name strings."
                    )
            elif p.param_type == "column":
                if not isinstance(val, str) or not val.strip():
                    raise ValidationError(f"Parameter '{p.name}' must be a non-empty column name string.")
            elif p.param_type == "float":
                try:
                    val = float(val)
                except (TypeError, ValueError) as e:
                    raise ValidationError(f"Parameter '{p.name}' must be numeric, got '{val}'.") from e
                if not math.isfinite(val):
                    raise ValidationError(f"Parameter '{p.name}' must be finite, got '{val}'.")
                if p.name == "alpha" and not (0.0 < val < 1.0):
                    raise ValidationError(f"Parameter 'alpha' must be in (0, 1), got {val}.")
            elif p.param_type == "int":
                try:
                    if isinstance(val, bool):
                        raise ValueError("bool is not int")
                    val = int(val)
                except (TypeError, ValueError) as e:
                    raise ValidationError(f"Parameter '{p.name}' must be an integer, got '{val}'.") from e
            elif p.param_type == "bool":
                val = bool(val)
            elif p.param_type == "dict":
                if not isinstance(val, dict):
                    raise ValidationError(f"Parameter '{p.name}' must be a dictionary, got {type(val).__name__}.")

            if p.allowed_values and val not in p.allowed_values:
                raise ValidationError(
                    f"Parameter '{p.name}' value '{val}' not in allowed values {p.allowed_values}."
                )
            resolved[p.name] = val
        elif p.default is not None:
            resolved[p.name] = p.default
        elif p.required:
            raise ValidationError(
                f"Missing required parameter '{p.name}' for blueprint '{spec.blueprint_id}'."
            )
    return resolved
