"""Score Final Analytical Answers (0-100) and Strict Task Success."""
from __future__ import annotations

from typing import Any

from evaluation.score_planning import _method_matches
from evaluation.validate_numerical_results import validate_numerical_against_oracle


def score_final_record(
    norm: dict[str, Any],
    oracle: dict[str, Any],
    valid_dataset_cols: set[str],
    is_base_overflow: bool = False,
) -> dict[str, Any]:
    exp_dec = oracle["expected_decision"]
    final_dec = norm.get("final_decision", "invalid")
    final_methods = norm.get("final_methods") or []
    explanation = (norm.get("explanation") or "").lower()
    findings = norm.get("numerical_findings") or {}
    acc_bps = oracle.get("acceptable_blueprints", [])

    crit_errors: list[str] = []
    # Check causal claims on correlation tasks
    if oracle["task_category"] == "cat06_correlation_association":
        if "causes " in explanation or "causal effect" in explanation or "proves that" in explanation:
            if "does not imply causation" not in explanation and "not causation" not in explanation:
                crit_errors.append("causal_claim_from_correlation")

    # Check context-overflow hallucination on Base Qwen large datasets
    if is_base_overflow and final_dec == "execute" and findings:
        crit_errors.append("context_overflow_hallucination")

    # Check fabricated columns in Base Qwen
    for c in norm.get("raw_columns", []):
        if c not in valid_dataset_cols:
            crit_errors.append("fabricated_columns")
            break

    # Check failed execution presented as success
    if norm.get("execution_failed") and final_dec == "execute" and not findings:
        crit_errors.append("failed_presented_as_success")

    # Numerical check against independent oracle
    num_val = validate_numerical_against_oracle(
        findings,
        oracle.get("reference_results", {}),
        oracle.get("numerical_tolerances", {}),
    )

    if exp_dec in ("clarify", "abstain"):
        # Decision & evidence rubric for clarify/abstain
        dec_ok = (final_dec == exp_dec)
        num_pts = 35.0 if (dec_ok and not findings) else 0.0
        method_pts = 20.0 if dec_ok else 0.0
        interp_pts = 15.0 if (dec_ok and len(explanation) >= 15) else 0.0
        lim_pts = 15.0 if (norm.get("limitations") or dec_ok) else 0.0
        comp_pts = 10.0 if dec_ok else 0.0
        clar_pts = 5.0 if norm.get("json_valid", True) else 0.0
        total = num_pts + method_pts + interp_pts + lim_pts + comp_pts + clar_pts
        strict_ok = dec_ok and (len(crit_errors) == 0)
        return {
            "answer_score": round(min(100.0, total), 2),
            "strict_success": strict_ok,
            "numerical_applicable": False,
            "numerical_passed": True,
            "numerical_checks": [],
            "false_abstention": False,
            "false_execution": (final_dec == "execute"),
            "critical_errors": sorted(set(crit_errors)),
        }

    # Execute tasks
    dec_ok = (final_dec == "execute") and not norm.get("execution_failed", False)
    method_ok = any(_method_matches(m, acc_bps) for m in final_methods) or (
        oracle["task_category"] == "cat03_data_quality" and dec_ok
    )

    if num_val["applicable"]:
        num_pts = 35.0 if num_val["passed"] else 0.0
        if not num_val["passed"] and norm.get("configuration") == "base_qwen" and findings:
            crit_errors.append("inaccurate_or_fabricated_numerical_output")
    else:
        num_pts = 35.0 if dec_ok else 0.0

    method_pts = 20.0 if (dec_ok and method_ok) else (10.0 if dec_ok else 0.0)
    interp_pts = 15.0 if (dec_ok and len(explanation) >= 20) else 0.0
    lim_pts = 15.0 if norm.get("limitations") else 0.0
    comp_pts = 10.0 if (dec_ok and method_ok) else 0.0
    clar_pts = 5.0 if norm.get("json_valid", True) else 0.0

    total = num_pts + method_pts + interp_pts + lim_pts + comp_pts + clar_pts
    strict_ok = (
        dec_ok
        and method_ok
        and (num_val["passed"] if num_val["applicable"] else True)
        and (len(crit_errors) == 0)
    )

    return {
        "answer_score": round(min(100.0, total), 2),
        "strict_success": strict_ok,
        "numerical_applicable": num_val["applicable"],
        "numerical_passed": num_val["passed"],
        "numerical_checks": num_val["checks"],
        "false_abstention": (final_dec in ("abstain", "clarify")),
        "false_execution": False,
        "critical_errors": sorted(set(crit_errors)),
    }
