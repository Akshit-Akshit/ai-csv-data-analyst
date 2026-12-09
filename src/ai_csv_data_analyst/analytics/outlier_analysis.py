"""Outlier Detection Methods (IQR, Modified Z-score, Z-score)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus
from ai_csv_data_analyst.statistics.statistical_validation import (
    extract_clean_numeric,
    make_result,
)


def detect_outliers(
    df: pd.DataFrame,
    column: str,
    method: str = "iqr",
    threshold: float | None = None,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """
    Detect statistical outlier candidates using IQR, Modified Z-score, or Z-score.
    Distinguishes statistical outlier candidates from confirmed data errors.
    """
    method_norm = method.lower().strip()
    if method_norm not in {"iqr", "modified_z", "z_score"}:
        raise ValueError(f"Unsupported outlier method '{method}'. Choose iqr, modified_z, or z_score.")

    clean = extract_clean_numeric(df, column, config)
    vals = clean.values
    n = int(len(vals))
    if n < 4:
        return make_result(
            procedure_name="outlier_analysis",
            input_references={"column": column},
            parameters={"method": method_norm, "threshold": threshold},
            sample_size=n,
            outputs={},
            errors=[f"At least 4 valid observations are required for outlier detection (got {n})."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    warnings: list[str] = []
    if method_norm == "iqr":
        k = float(threshold if threshold is not None else 1.5)
        q1, q3 = np.quantile(vals, [0.25, 0.75], method="linear")
        iqr = float(q3 - q1)
        lower = float(q1 - k * iqr)
        upper = float(q3 + k * iqr)
        mask = (vals < lower) | (vals > upper)
        bounds = {"lower_fence": round(lower, 6), "upper_fence": round(upper, 6), "iqr": round(iqr, 6)}
    elif method_norm == "modified_z":
        thresh = float(threshold if threshold is not None else 3.5)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad == 0:
            warnings.append("MAD is 0; Modified Z-score cannot separate outliers when >50% of values are identical.")
            mask = np.zeros(n, dtype=bool)
        else:
            mod_z = 0.6745 * np.abs(vals - med) / mad
            mask = mod_z > thresh
        bounds = {"median": round(med, 6), "mad": round(mad, 6), "threshold": thresh}
    else:
        thresh = float(threshold if threshold is not None else 3.0)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        if std == 0:
            warnings.append("Standard deviation is 0; Z-score outlier detection is undefined for constant data.")
            mask = np.zeros(n, dtype=bool)
        else:
            z = np.abs(vals - mean) / std
            mask = z > thresh
        bounds = {"mean": round(mean, 6), "std_dev": round(std, 6), "threshold": thresh}

    outlier_vals = vals[mask]
    count = int(len(outlier_vals))
    pct = (count / n) * 100.0

    return make_result(
        procedure_name="outlier_analysis",
        input_references={"column": column},
        parameters={"method": method_norm, "threshold": threshold},
        sample_size=n,
        outputs={
            "column": column,
            "method": method_norm,
            "outlier_count": count,
            "outlier_percentage": round(pct, 4),
            "bounds": bounds,
            "sample_outliers": [round(float(v), 6) for v in outlier_vals[:15]],
            "interpretation_note": "Outlier candidates represent extreme observations, not necessarily data-quality errors.",
        },
        warnings=warnings,
    )
