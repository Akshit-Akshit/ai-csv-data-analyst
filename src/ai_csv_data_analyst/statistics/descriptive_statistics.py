"""Deterministic Descriptive Statistics."""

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


def compute_descriptive_statistics(
    df: pd.DataFrame,
    column: str,
    config: ProfilingConfig | None = None,
    ddof: int = 1,
) -> AnalysisResult:
    """
    Compute comprehensive descriptive statistics for a numeric column.

    Documents sample (ddof=1) vs population (ddof=0) variance, quantile method
    ('linear'), effective sample size, and handles constant or small-sample columns.
    """
    clean = extract_clean_numeric(df, column, config)
    vals = clean.values
    n = int(len(vals))
    warnings: list[str] = []

    if clean.missing_count > 0:
        warnings.append(f"Excluded {clean.missing_count} missing observation(s); effective n={n}.")
    if clean.invalid_count > 0:
        warnings.append(f"Excluded {clean.invalid_count} invalid/non-finite observation(s).")

    if n == 0:
        return make_result(
            procedure_name="descriptive_statistics",
            input_references={"column": column, "total_rows": clean.total_rows},
            parameters={"ddof": ddof, "quantile_method": "linear"},
            sample_size=0,
            outputs={},
            warnings=warnings,
            errors=[f"No valid numeric observations in column '{column}'."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    min_val = float(np.min(vals))
    max_val = float(np.max(vals))
    range_val = max_val - min_val
    q1, q2, q3 = [float(x) for x in np.quantile(vals, [0.25, 0.50, 0.75], method="linear")]
    iqr_val = q3 - q1

    # Mode (using scipy)
    mode_res = stats.mode(vals, keepdims=True)
    mode_val = float(mode_res.mode[0])
    mode_count = int(mode_res.count[0])

    is_constant = bool(np.all(vals == vals[0]))
    if is_constant:
        warnings.append("Column is constant; variance, skewness, and kurtosis are degenerate.")

    pop_var = float(np.var(vals, ddof=0))
    pop_std = float(np.std(vals, ddof=0))

    if n > ddof:
        sample_var = float(np.var(vals, ddof=ddof))
        sample_std = float(np.std(vals, ddof=ddof))
    else:
        sample_var = None
        sample_std = None
        warnings.append(f"Sample size n={n} is too small for ddof={ddof} variance.")

    skewness = float(stats.skew(vals, bias=False)) if n >= 3 and not is_constant else None
    kurtosis = float(stats.kurtosis(vals, fisher=True, bias=False)) if n >= 4 and not is_constant else None

    cv: float | None = None
    if sample_std is not None and abs(mean_val) > 1e-12 and not is_constant:
        cv = float(sample_std / abs(mean_val))

    outputs: dict[str, Any] = {
        "column": column,
        "count": n,
        "total_rows": clean.total_rows,
        "missing_count": clean.missing_count,
        "invalid_count": clean.invalid_count,
        "mean": round(mean_val, 6),
        "median": round(median_val, 6),
        "mode": round(mode_val, 6),
        "mode_count": mode_count,
        "min": round(min_val, 6),
        "max": round(max_val, 6),
        "range": round(range_val, 6),
        "q1": round(q1, 6),
        "q2": round(q2, 6),
        "q3": round(q3, 6),
        "iqr": round(iqr_val, 6),
        "sample_variance": round(sample_var, 6) if sample_var is not None else None,
        "sample_std_dev": round(sample_std, 6) if sample_std is not None else None,
        "population_variance": round(pop_var, 6),
        "population_std_dev": round(pop_std, 6),
        "skewness": round(skewness, 6) if skewness is not None and math.isfinite(skewness) else None,
        "excess_kurtosis": round(kurtosis, 6) if kurtosis is not None and math.isfinite(kurtosis) else None,
        "coefficient_of_variation": round(cv, 6) if cv is not None else None,
        "is_constant": is_constant,
    }

    return make_result(
        procedure_name="descriptive_statistics",
        input_references={"column": column, "total_rows": clean.total_rows},
        parameters={
            "variance_convention": f"sample (ddof={ddof})" if ddof == 1 else f"population (ddof={ddof})",
            "ddof": ddof,
            "quantile_method": "linear",
        },
        sample_size=n,
        outputs=outputs,
        assumption_diagnostics={"is_constant": is_constant, "effective_n": n},
        warnings=warnings,
        evidence_strength="strong" if n >= 30 else "moderate" if n >= 10 else "weak",
    )
