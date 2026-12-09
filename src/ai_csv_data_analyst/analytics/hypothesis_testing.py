"""Hypothesis Testing with Assumption Checks, Confidence Intervals, and Effect Sizes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus
from ai_csv_data_analyst.statistics.statistical_validation import (
    extract_clean_numeric,
    extract_clean_pair,
    make_result,
)


def run_one_sample_t_test(
    df: pd.DataFrame,
    column: str,
    popmean: float,
    alpha: float = 0.05,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """One-sample t-test with CI, Cohen's d, and Shapiro-Wilk normality check."""
    clean = extract_clean_numeric(df, column, config)
    vals = clean.values
    n = int(len(vals))
    if n < 3:
        return make_result(
            "one_sample_t_test", {"column": column}, {"popmean": popmean, "alpha": alpha},
            n, {}, errors=[f"At least 3 valid observations required (got {n})."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    if sd == 0.0 or not math.isfinite(sd):
        return make_result(
            "one_sample_t_test", {"column": column}, {"popmean": popmean, "alpha": alpha},
            n, {}, errors=["Sample has zero variance (constant column); one-sample t-test is undefined."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )
    t_stat, p_val = stats.ttest_1samp(vals, popmean=popmean)
    if not (math.isfinite(float(t_stat)) and math.isfinite(float(p_val))):
        return make_result(
            "one_sample_t_test", {"column": column}, {"popmean": popmean, "alpha": alpha},
            n, {}, errors=["One-sample t-test produced non-finite test statistics."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    ci = [round(mean - t_crit * se, 6), round(mean + t_crit * se, 6)]
    cohens_d = (mean - popmean) / sd

    warnings: list[str] = []
    norm_p = None
    if 3 <= n <= 5000:
        _, norm_p_val = stats.shapiro(vals)
        norm_p = round(float(norm_p_val), 6)
        if norm_p_val < alpha and n < 30:
            warnings.append("Sample deviates from normality (Shapiro-Wilk p < alpha) with n < 30; interpret t-test cautiously.")

    return make_result(
        procedure_name="one_sample_t_test",
        input_references={"column": column},
        parameters={"popmean": popmean, "alpha": alpha},
        sample_size=n,
        outputs={
            "null_hypothesis": f"mean({column}) == {popmean}",
            "alternative_hypothesis": f"mean({column}) != {popmean}",
            "sample_mean": round(mean, 6),
            "t_statistic": round(float(t_stat), 6),
            "p_value": round(float(p_val), 6),
            "degrees_of_freedom": n - 1,
            "reject_null": bool(p_val < alpha),
            "confidence_interval_95": ci,
            "cohens_d": round(float(cohens_d), 6),
        },
        assumption_diagnostics={"shapiro_p_value": norm_p},
        warnings=warnings,
        evidence_strength="strong" if p_val < 0.01 else "moderate" if p_val < alpha else "weak",
    )


def run_independent_t_test(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    group_a: Any | None = None,
    group_b: Any | None = None,
    alpha: float = 0.05,
    equal_var: bool | None = None,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """
    Independent two-sample t-test (Student or Welch). Automatically checks
    variance homogeneity (Levene's test) and provides Mann-Whitney U fallback info.
    """
    if value_col not in df.columns or group_col not in df.columns:
        raise KeyError("Specified value or group column not found.")

    sub = df[[group_col, value_col]].dropna()
    groups = [g for g in sub[group_col].astype(str).str.strip().unique() if g != ""]
    if group_a is not None and group_b is not None:
        g1_name, g2_name = str(group_a), str(group_b)
    elif len(groups) == 2:
        g1_name, g2_name = sorted(groups)
    else:
        return make_result(
            "independent_t_test", {"value_col": value_col, "group_col": group_col}, {"alpha": alpha},
            0, {}, errors=[f"Independent t-test requires exactly 2 groups (found {len(groups)})."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    df1 = sub[sub[group_col].astype(str).str.strip() == g1_name]
    df2 = sub[sub[group_col].astype(str).str.strip() == g2_name]
    x1 = extract_clean_numeric(df1, value_col, config).values
    x2 = extract_clean_numeric(df2, value_col, config).values
    n1, n2 = len(x1), len(x2)
    if n1 < 3 or n2 < 3:
        return make_result(
            "independent_t_test", {"value_col": value_col, "group_col": group_col}, {"alpha": alpha},
            n1 + n2, {}, errors=[f"Each group needs at least 3 valid observations (got {n1}, {n2})."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    _, lev_p = stats.levene(x1, x2)
    use_equal_var = equal_var if equal_var is not None else bool(lev_p >= alpha)
    t_stat, p_val = stats.ttest_ind(x1, x2, equal_var=use_equal_var)
    u_stat, u_p = stats.mannwhitneyu(x1, x2, alternative="two-sided")

    m1, m2 = float(np.mean(x1)), float(np.mean(x2))
    s1, s2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))
    pooled_sd = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    cohens_d = (m1 - m2) / pooled_sd if pooled_sd > 0 else 0.0

    return make_result(
        procedure_name="independent_t_test",
        input_references={"value_col": value_col, "group_col": group_col, "groups": [g1_name, g2_name]},
        parameters={"alpha": alpha, "equal_var": use_equal_var},
        sample_size=n1 + n2,
        outputs={
            "test_variant": "Student's t-test" if use_equal_var else "Welch's t-test",
            "group_a": {"name": g1_name, "n": n1, "mean": round(m1, 6), "std_dev": round(s1, 6)},
            "group_b": {"name": g2_name, "n": n2, "mean": round(m2, 6), "std_dev": round(s2, 6)},
            "mean_difference": round(m1 - m2, 6),
            "t_statistic": round(float(t_stat), 6),
            "p_value": round(float(p_val), 6),
            "reject_null": bool(p_val < alpha),
            "cohens_d": round(float(cohens_d), 6),
            "non_parametric_alternative": {
                "test": "mann_whitney_u",
                "statistic": round(float(u_stat), 6),
                "p_value": round(float(u_p), 6),
            },
        },
        assumption_diagnostics={"levene_p_value": round(float(lev_p), 6), "equal_variance_assumed": use_equal_var},
        evidence_strength="strong" if p_val < 0.01 else "moderate" if p_val < alpha else "weak",
    )


def run_paired_t_test(
    df: pd.DataFrame,
    col_before: str,
    col_after: str,
    alpha: float = 0.05,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """Paired-samples t-test on complete numeric pairs."""
    x, y, _, dropped = extract_clean_pair(df, col_before, col_after, config)
    n = int(len(x))
    if n < 3:
        return make_result(
            "paired_t_test", {"col_before": col_before, "col_after": col_after}, {"alpha": alpha},
            n, {}, errors=[f"At least 3 complete pairs required (got {n})."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    t_stat, p_val = stats.ttest_rel(x, y)
    diff = x - y
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    cohens_d = mean_diff / sd_diff if sd_diff > 0 else 0.0
    warnings = [f"Excluded {dropped} incomplete pair(s)."] if dropped > 0 else []

    return make_result(
        procedure_name="paired_t_test",
        input_references={"col_before": col_before, "col_after": col_after},
        parameters={"alpha": alpha},
        sample_size=n,
        outputs={
            "mean_difference": round(mean_diff, 6),
            "t_statistic": round(float(t_stat), 6),
            "p_value": round(float(p_val), 6),
            "degrees_of_freedom": n - 1,
            "reject_null": bool(p_val < alpha),
            "cohens_d": round(float(cohens_d), 6),
        },
        warnings=warnings,
    )


def run_one_way_anova(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    alpha: float = 0.05,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """One-way ANOVA (with Levene check, Welch's ANOVA fallback, and Kruskal-Wallis)."""
    if value_col not in df.columns or group_col not in df.columns:
        raise KeyError("Specified value or group column not found.")

    sub = df[[group_col, value_col]].dropna()
    group_arrays: list[np.ndarray] = []
    group_summaries: list[dict[str, Any]] = []

    for g_name, g_df in sub.groupby(sub[group_col].astype(str).str.strip()):
        if not g_name:
            continue
        arr = extract_clean_numeric(g_df, value_col, config).values
        if len(arr) >= 2:
            group_arrays.append(arr)
            group_summaries.append({
                "group": g_name,
                "n": int(len(arr)),
                "mean": round(float(np.mean(arr)), 6),
                "std_dev": round(float(np.std(arr, ddof=1)), 6),
            })

    if len(group_arrays) < 2:
        return make_result(
            "one_way_anova", {"value_col": value_col, "group_col": group_col}, {"alpha": alpha},
            0, {}, errors=["At least 2 groups with >=2 valid observations each are required."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    f_stat, p_val = stats.f_oneway(*group_arrays)
    _, lev_p = stats.levene(*group_arrays)
    kw_stat, kw_p = stats.kruskal(*group_arrays)

    # Eta-squared effect size
    all_vals = np.concatenate(group_arrays)
    grand_mean = float(np.mean(all_vals))
    ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in group_arrays)
    ss_total = float(np.sum((all_vals - grand_mean) ** 2))
    eta_sq = ss_between / ss_total if ss_total > 0 else 0.0

    # Welch's ANOVA when Levene fails
    welch_res: dict[str, Any] | None = None
    if lev_p < alpha:
        w_res = stats.f_oneway(*group_arrays, equal_var=False) if hasattr(stats, "f_oneway") else None
        try:
            # scipy >= 1.13 supports equal_var=False on f_oneway; fallback if not
            f_w, p_w = stats.f_oneway(*group_arrays, equal_var=False)
            welch_res = {"f_statistic": round(float(f_w), 6), "p_value": round(float(p_w), 6)}
        except TypeError:
            welch_res = None

    return make_result(
        procedure_name="one_way_anova",
        input_references={"value_col": value_col, "group_col": group_col},
        parameters={"alpha": alpha},
        sample_size=int(len(all_vals)),
        outputs={
            "groups": group_summaries,
            "f_statistic": round(float(f_stat), 6),
            "p_value": round(float(p_val), 6),
            "eta_squared": round(float(eta_sq), 6),
            "reject_null": bool(p_val < alpha),
            "welch_anova": welch_res,
            "kruskal_wallis": {"h_statistic": round(float(kw_stat), 6), "p_value": round(float(kw_p), 6)},
        },
        assumption_diagnostics={"levene_p_value": round(float(lev_p), 6), "equal_variances": bool(lev_p >= alpha)},
    )


def run_chi_square_test(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    alpha: float = 0.05,
) -> AnalysisResult:
    """Chi-square test of independence between two categorical variables."""
    from ai_csv_data_analyst.statistics.correlation_analysis import compute_categorical_association

    res = compute_categorical_association(df, col_x, col_y)
    if res.status == ExecutionStatus.SUCCESS:
        res.procedure_name = "chi_square_test"
        res.parameters["alpha"] = alpha
        res.outputs["reject_null"] = bool(res.outputs["p_value"] < alpha)
    return res
