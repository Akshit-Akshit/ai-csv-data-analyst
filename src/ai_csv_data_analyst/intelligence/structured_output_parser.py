"""
Structured Output Parser & Whitelist Validator.

Never trusts an LLM response merely because it is valid JSON.
Validates blueprint IDs, column names, semantic compatibility, and required
clarification/abstention fields against whitelists.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ai_csv_data_analyst.blueprints.blueprint_registry import BlueprintRegistry
from ai_csv_data_analyst.core.exceptions import LLMError
from ai_csv_data_analyst.profiling.profiling_schemas import (
    CompactDatasetProfile,
    ExtendedSemanticType,
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_NUMERIC_EXT_TYPES = {
    ExtendedSemanticType.NUMERIC_MEASUREMENT.value,
    ExtendedSemanticType.ORDINAL.value,
}
_CAT_EXT_TYPES = {
    ExtendedSemanticType.CATEGORICAL.value,
    ExtendedSemanticType.BINARY.value,
    ExtendedSemanticType.BOOLEAN.value,
}


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a single JSON object from raw LLM output."""
    if not raw_text or not raw_text.strip():
        raise LLMError("LLM returned empty output.")

    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("Could not locate valid JSON object in LLM output.", {"raw_text": raw_text[:300]})
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise LLMError(f"Malformed JSON in LLM output: {e}", {"raw_text": raw_text[:300]}) from e

    if not isinstance(parsed, dict):
        raise LLMError("LLM JSON output must be a JSON object.")
    return parsed


def _ext_type_matches(ext_type: str, expected_role: str) -> bool:
    if expected_role == "any":
        return True
    if expected_role == "numeric":
        return ext_type in _NUMERIC_EXT_TYPES
    if expected_role == "categorical":
        return ext_type in _CAT_EXT_TYPES
    if expected_role == "datetime":
        return ext_type == ExtendedSemanticType.DATETIME.value
    return True


def validate_plan_against_whitelist(
    plan_dict: dict[str, Any],
    registry: BlueprintRegistry,
    valid_columns: set[str],
    compact_profile: CompactDatasetProfile | None = None,
) -> tuple[bool, list[str]]:
    """
    Validate an LLM-proposed analytical plan against registered blueprints,
    actual dataset columns, semantic roles, and decision completeness.
    """
    errors: list[str] = []
    decision = plan_dict.get("decision", "recommend_analysis")
    if decision not in {"recommend_analysis", "request_information", "abstain"}:
        errors.append(f"Invalid decision '{decision}'.")
        return False, errors

    if decision == "request_information":
        if plan_dict.get("blueprint_id") is not None:
            errors.append("Decision 'request_information' must not specify a blueprint_id.")
        clar = plan_dict.get("clarification_question")
        if not isinstance(clar, str) or len(clar.strip()) < 8:
            errors.append("Decision 'request_information' requires a non-empty 'clarification_question'.")
        return len(errors) == 0, errors

    if decision == "abstain":
        rationale = plan_dict.get("rationale")
        if not isinstance(rationale, str) or len(rationale.strip()) < 5:
            errors.append("Decision 'abstain' requires a non-empty 'rationale'.")
        return len(errors) == 0, errors

    # decision == "recommend_analysis"
    bp_id = plan_dict.get("blueprint_id")
    if not bp_id or not isinstance(bp_id, str) or not registry.has(bp_id):
        errors.append(f"Unknown or disallowed blueprint_id '{bp_id}'.")

    params = plan_dict.get("parameters", {})
    if not isinstance(params, dict):
        errors.append("Parameters must be a JSON object.")
    else:
        spec = registry.get(bp_id) if bp_id and registry.has(bp_id) else None
        if spec:
            for col_param, expected_role in spec.required_columns.items():
                val = params.get(col_param)
                if val is None:
                    errors.append(f"Missing required column parameter '{col_param}'.")
                    continue
                if expected_role and col_param in ("columns", "predictor_cols") and not isinstance(val, list):
                    errors.append(f"Parameter '{col_param}' must be a list of column names.")
                    continue
                col_list = val if isinstance(val, list) else [val]
                if not col_list:
                    errors.append(f"Parameter '{col_param}' cannot be empty.")
                    continue
                for cname in col_list:
                    if not isinstance(cname, str) or cname not in valid_columns:
                        errors.append(f"Parameter '{col_param}' references non-existent column '{cname}'.")
                    elif compact_profile and cname in compact_profile.columns:
                        ext_t = compact_profile.columns[cname].extended_type
                        if not _ext_type_matches(ext_t, expected_role):
                            errors.append(
                                f"Column '{cname}' (type={ext_t}) is incompatible with required role '{expected_role}'."
                            )

    return len(errors) == 0, errors
