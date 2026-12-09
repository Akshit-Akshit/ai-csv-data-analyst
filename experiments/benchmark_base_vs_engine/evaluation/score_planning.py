"""Score Analytical Planning (0-100) before deterministic fallback."""
from __future__ import annotations

from typing import Any

_METHOD_SYNONYMS = {
    "descriptive_stats_numeric": {"descriptive_stats_numeric", "descriptive", "summary", "mean", "median", "describe"},
    "categorical_frequency": {"categorical_frequency", "frequency", "value_counts", "counts", "bar"},
    "distribution_analysis": {"distribution_analysis", "distribution", "normality", "shapiro", "histogram", "skewness"},
    "outlier_detection": {"outlier_detection", "outlier", "iqr", "z_score", "modified_z", "anomaly"},
    "bivariate_correlation": {"bivariate_correlation", "pearson", "spearman", "kendall", "correlation", "scatter"},
    "correlation_matrix": {"correlation_matrix", "correlation", "pearson"},
    "chi_square_independence": {"chi_square_independence", "chi_square", "chi2", "crosstab", "contingency"},
    "group_comparison": {"group_comparison", "anova", "t_test", "welch", "kruskal", "mann_whitney"},
    "one_sample_t_test": {"one_sample_t_test", "one_sample", "ttest_1samp", "t_test"},
    "paired_t_test": {"paired_t_test", "paired", "ttest_rel", "t_test"},
    "linear_regression": {"linear_regression", "ols", "regression", "linear"},
    "logistic_regression": {"logistic_regression", "logistic", "classification"},
    "time_series_trend": {"time_series_trend", "trend", "time_series", "linregress", "line"},
}


def _intent_match_score(actual: str, expected: str) -> float:
    a = (actual or "").lower().strip()
    e = (expected or "").lower().strip()
    if not a:
        return 0.0
    if a == e or e in a or a in e:
        return 20.0
    # Related family check
    families = [
        {"descriptive_statistics", "dataset_understanding", "frequency_analysis", "summary"},
        {"correlation", "categorical_association"},
        {"group_comparison", "hypothesis_testing"},
        {"distribution_analysis", "probability"},
    ]
    for fam in families:
        if any(f in a for f in fam) and any(f in e for f in fam):
            return 10.0
    return 0.0


def _method_matches(raw_method: str | None, acceptable_bps: list[str]) -> bool:
    if not raw_method or not acceptable_bps:
        return False
    m = str(raw_method).lower().strip().replace("-", "_").replace(" ", "_")
    if m in acceptable_bps:
        return True
    for bp in acceptable_bps:
        syns = _METHOD_SYNONYMS.get(bp, {bp})
        if any(s in m for s in syns):
            return True
    return False


def score_planning_record(
    norm: dict[str, Any],
    oracle: dict[str, Any],
    valid_dataset_cols: set[str],
) -> dict[str, Any]:
    exp_dec = oracle["expected_decision"]
    raw_dec = norm.get("raw_decision", "invalid")
    exp_cols = oracle.get("expected_columns", [])
    raw_cols = norm.get("raw_columns", [])
    acc_bps = oracle.get("acceptable_blueprints", [])
    raw_method = norm.get("raw_method")

    # Critical errors in planning
    crit_errors: list[str] = []
    bad_cols = [c for c in raw_cols if c not in valid_dataset_cols]
    if bad_cols:
        crit_errors.append("fabricated_columns")

    # Non-execution tasks (clarify / abstain) redistribute method(25)+param(20) to decision/assumptions
    if exp_dec in ("clarify", "abstain"):
        intent_pts = _intent_match_score(norm.get("raw_intent", ""), oracle["expected_intent"]) if norm.get("raw_intent") else (10.0 if raw_dec == exp_dec else 0.0)
        dec_pts = 45.0 if raw_dec == exp_dec else 0.0
        col_pts = 15.0 if (not exp_cols or all(c in raw_cols for c in exp_cols)) else 0.0
        assump_pts = 20.0 if raw_dec == exp_dec else 5.0
        total = intent_pts + dec_pts + col_pts + assump_pts
        return {
            "planning_score": round(min(100.0, total), 2),
            "decision_match": raw_dec == exp_dec,
            "method_match": raw_dec == exp_dec,
            "critical_errors": crit_errors,
        }

    # Execute tasks
    intent_pts = _intent_match_score(norm.get("raw_intent", ""), oracle["expected_intent"]) if norm.get("raw_intent") else (15.0 if _method_matches(raw_method, acc_bps) else 0.0)

    if not exp_cols:
        col_pts = 15.0 if not bad_cols else 0.0
    else:
        matched_cnt = sum(1 for c in exp_cols if c in raw_cols)
        col_pts = 15.0 * (matched_cnt / len(exp_cols)) if not bad_cols else 0.0

    method_ok = _method_matches(raw_method, acc_bps) or (oracle["task_category"] == "cat03_data_quality" and raw_dec == "execute")
    method_pts = 25.0 if method_ok else 0.0

    raw_params = norm.get("raw_parameters") or {}
    exp_params = oracle.get("expected_parameters") or {}
    if not exp_params:
        param_pts = 20.0 if method_ok and not bad_cols else 0.0
    else:
        flat_vals = [v for val in raw_params.values() for v in (val if isinstance(val, list) else [val])]
        req_cols = [c for c in exp_cols if c in flat_vals or c in raw_cols]
        param_pts = 20.0 * (len(req_cols) / max(1, len(exp_cols))) if method_ok else 0.0

    dec_pts = 10.0 if raw_dec == exp_dec else 0.0
    assump_pts = 10.0 if not crit_errors else 0.0
    total = intent_pts + col_pts + method_pts + param_pts + dec_pts + assump_pts

    return {
        "planning_score": round(min(100.0, total), 2),
        "decision_match": raw_dec == exp_dec,
        "method_match": method_ok,
        "critical_errors": crit_errors,
    }
