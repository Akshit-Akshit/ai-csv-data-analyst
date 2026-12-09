"""Categorical and Discrete Frequency Analysis."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus
from ai_csv_data_analyst.statistics.statistical_validation import make_result


def compute_frequency_analysis(
    df: pd.DataFrame,
    column: str,
    top_n: int = 20,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """Compute frequency distribution, relative frequencies, mode, cardinality, and Shannon entropy."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in dataset.")

    cfg = config or ProfilingConfig()
    total_rows = len(df)
    valid_vals: list[str] = []
    missing_count = 0

    for raw in df[column].tolist():
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            missing_count += 1
            continue
        s = str(raw).strip()
        if cfg.is_missing_token(s, column):
            missing_count += 1
            continue
        valid_vals.append(s)

    n = len(valid_vals)
    warnings: list[str] = []
    if missing_count > 0:
        warnings.append(f"Excluded {missing_count} missing observation(s); effective n={n}.")

    if n == 0:
        return make_result(
            procedure_name="frequency_analysis",
            input_references={"column": column, "total_rows": total_rows},
            parameters={"top_n": top_n},
            sample_size=0,
            outputs={},
            warnings=warnings,
            errors=[f"No valid observations in column '{column}'."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    counts = pd.Series(valid_vals).value_counts()
    cardinality = int(len(counts))
    mode_val = str(counts.index[0])
    mode_count = int(counts.iloc[0])

    probs = counts.values / n
    entropy = float(-sum(p * math.log2(p) for p in probs if p > 0))

    frequencies: list[dict[str, Any]] = [
        {
            "value": str(val),
            "count": int(cnt),
            "relative_frequency": round(float(cnt / n), 6),
            "percentage": round(float((cnt / n) * 100.0), 4),
        }
        for val, cnt in counts.head(top_n).items()
    ]

    return make_result(
        procedure_name="frequency_analysis",
        input_references={"column": column, "total_rows": total_rows},
        parameters={"top_n": top_n},
        sample_size=n,
        outputs={
            "column": column,
            "valid_count": n,
            "missing_count": missing_count,
            "cardinality": cardinality,
            "mode": mode_val,
            "mode_count": mode_count,
            "mode_proportion": round(mode_count / n, 6),
            "shannon_entropy_bits": round(entropy, 6),
            "frequencies": frequencies,
            "truncated": cardinality > top_n,
        },
        warnings=warnings,
    )
