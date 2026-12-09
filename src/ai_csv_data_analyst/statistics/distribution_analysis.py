"""Distribution Analysis, Normality Assessment, and Suitability-Checked Fitting."""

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
    make_result,
)


def analyze_distribution(
    df: pd.DataFrame,
    column: str,
    bins: int | str = "auto",
    alpha: float = 0.05,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """
    Analyze empirical distribution shape, normality, and mathematically suitable
    candidate distributions without forcing inappropriate distributions.
    """
    clean = extract_clean_numeric(df, column, config)
    vals = clean.values
    n = int(len(vals))
    warnings: list[str] = []

    if n < 8:
        return make_result(
            procedure_name="distribution_analysis",
            input_references={"column": column},
            parameters={"bins": bins, "alpha": alpha},
            sample_size=n,
            outputs={},
            warnings=warnings,
            errors=[f"At least 8 valid observations are required for distribution analysis (got {n})."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    is_constant = bool(np.all(vals == vals[0]))
    if is_constant:
        return make_result(
            procedure_name="distribution_analysis",
            input_references={"column": column},
            parameters={"bins": bins, "alpha": alpha},
            sample_size=n,
            outputs={"is_constant": True, "constant_value": float(vals[0])},
            warnings=["Column is constant; distribution fitting and normality tests do not apply."],
            status=ExecutionStatus.PARTIAL,
            evidence_strength="none",
        )

    counts, bin_edges = np.histogram(vals, bins=bins)
    skew = float(stats.skew(vals, bias=False))
    kurt = float(stats.kurtosis(vals, fisher=True, bias=False))

    if abs(skew) < 0.5:
        shape = "approximately_symmetric"
    elif skew > 0.5:
        shape = "right_skewed"
    else:
        shape = "left_skewed"

    # Normality assessment
    normality: dict[str, Any] = {}
    if n <= 5000:
        stat, pval = stats.shapiro(vals)
        normality = {
            "test": "shapiro_wilk",
            "statistic": round(float(stat), 6),
            "p_value": round(float(pval), 6),
            "is_normal_at_alpha": bool(pval >= alpha),
        }
    elif n >= 20:
        stat, pval = stats.normaltest(vals)
        normality = {
            "test": "dagostino_pearson",
            "statistic": round(float(stat), 6),
            "p_value": round(float(pval), 6),
            "is_normal_at_alpha": bool(pval >= alpha),
        }

    # Suitability-checked candidate distribution fits (Kolmogorov-Smirnov for continuous)
    candidate_fits: list[dict[str, Any]] = []
    is_integer_valued = bool(np.all(np.isclose(vals, np.round(vals))))
    all_non_negative = bool(np.all(vals >= 0))

    # 1. Normal
    mu, sigma = float(np.mean(vals)), float(np.std(vals, ddof=1))
    if sigma > 0:
        ks_stat, ks_p = stats.kstest(vals, "norm", args=(mu, sigma))
        candidate_fits.append({
            "distribution": "normal",
            "parameters": {"mean": round(mu, 6), "std": round(sigma, 6)},
            "ks_statistic": round(float(ks_stat), 6),
            "ks_p_value": round(float(ks_p), 6),
            "plausible": bool(ks_p >= alpha),
        })

    # 2. Uniform
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmax > vmin:
        ks_stat, ks_p = stats.kstest(vals, "uniform", args=(vmin, vmax - vmin))
        candidate_fits.append({
            "distribution": "uniform",
            "parameters": {"loc": round(vmin, 6), "scale": round(vmax - vmin, 6)},
            "ks_statistic": round(float(ks_stat), 6),
            "ks_p_value": round(float(ks_p), 6),
            "plausible": bool(ks_p >= alpha),
        })

    # 3. Exponential (only if strictly non-negative continuous)
    if all_non_negative and not is_integer_valued:
        scale_exp = float(np.mean(vals))
        if scale_exp > 0:
            ks_stat, ks_p = stats.kstest(vals, "expon", args=(0.0, scale_exp))
            candidate_fits.append({
                "distribution": "exponential",
                "parameters": {"scale": round(scale_exp, 6)},
                "ks_statistic": round(float(ks_stat), 6),
                "ks_p_value": round(float(ks_p), 6),
                "plausible": bool(ks_p >= alpha),
            })

    # 4. Poisson (only if non-negative integers)
    if all_non_negative and is_integer_valued:
        lam = float(np.mean(vals))
        var_mean_ratio = float(np.var(vals, ddof=1) / lam) if lam > 0 else math.nan
        candidate_fits.append({
            "distribution": "poisson",
            "parameters": {"lambda": round(lam, 6)},
            "dispersion_ratio_var_over_mean": round(var_mean_ratio, 4) if math.isfinite(var_mean_ratio) else None,
            "plausible": bool(0.5 <= var_mean_ratio <= 2.0) if math.isfinite(var_mean_ratio) else False,
            "note": "Evaluated via dispersion ratio (Poisson expects variance ≈ mean).",
        })

    return make_result(
        procedure_name="distribution_analysis",
        input_references={"column": column},
        parameters={"bins": str(bins), "alpha": alpha},
        sample_size=n,
        outputs={
            "column": column,
            "shape": shape,
            "skewness": round(skew, 6),
            "excess_kurtosis": round(kurt, 6),
            "normality_test": normality,
            "histogram": {
                "counts": [int(c) for c in counts],
                "bin_edges": [round(float(e), 6) for e in bin_edges],
            },
            "candidate_fits": candidate_fits,
        },
        assumption_diagnostics={
            "is_integer_valued": is_integer_valued,
            "all_non_negative": all_non_negative,
        },
        warnings=warnings,
    )
