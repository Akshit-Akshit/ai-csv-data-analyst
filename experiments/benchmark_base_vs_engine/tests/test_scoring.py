"""Unit tests for scoring rubric and critical error detection."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.score_planning import score_planning_record
from evaluation.score_results import score_final_record


def test_critical_errors_force_strict_failure() -> None:
    oracle = {
        "case_id": "CASE_X",
        "dataset_id": "ds",
        "task_category": "cat06_correlation_association",
        "expected_decision": "execute",
        "expected_intent": "correlation",
        "expected_columns": ["x", "y"],
        "acceptable_blueprints": ["bivariate_correlation"],
        "expected_parameters": {"col_x": "x", "col_y": "y"},
        "reference_results": {"correlation": 0.9},
        "numerical_tolerances": {"correlation": {"abs": 0.01, "rel": 0.01}},
    }
    bad_norm = {
        "configuration": "base_qwen",
        "json_valid": True,
        "raw_decision": "execute",
        "raw_intent": "correlation",
        "raw_columns": ["x", "y"],
        "raw_method": "bivariate_correlation",
        "raw_parameters": {"col_x": "x", "col_y": "y"},
        "final_decision": "execute",
        "final_methods": ["bivariate_correlation"],
        "numerical_findings": {"correlation": 0.9},
        "explanation": "x causes y to increase significantly.",
        "limitations": ["sample"],
        "execution_failed": False,
    }
    res = score_final_record(bad_norm, oracle, {"x", "y"})
    assert "causal_claim_from_correlation" in res["critical_errors"]
    assert res["strict_success"] is False

    plan_res = score_planning_record(bad_norm, oracle, {"x", "y"})
    assert plan_res["planning_score"] == 100.0
