"""Deterministic Time-Series Trend Analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus
from ai_csv_data_analyst.parser import parse_numeric_auditable
from ai_csv_data_analyst.statistics.statistical_validation import make_result


def analyze_time_series_trend(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """
    Analyze temporal trend of a numeric column over a datetime column.
    Computes linear trend slope (per day), R-squared, p-value, Spearman monotonic
    trend, and overall start-to-end change without mutating source data.
    """
    if date_col not in df.columns or value_col not in df.columns:
        missing = [c for c in (date_col, value_col) if c not in df.columns]
        return make_result(
            "time_series_trend",
            {"date_col": date_col, "value_col": value_col},
            {},
            0,
            {},
            errors=[f"Column(s) not found: {missing}."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    cfg = config or ProfilingConfig()
    explicit_fmt = (
        cfg.per_column_date_formats.get(date_col)
        if hasattr(cfg, "per_column_date_formats")
        else None
    ) or (cfg.datetime_formats[0] if cfg.datetime_formats else None)

    raw_dates = df[date_col].tolist()
    raw_vals = df[value_col].tolist()

    parsed_dates: list[pd.Timestamp] = []
    parsed_vals: list[float] = []
    dropped = 0

    for rd, rv in zip(raw_dates, raw_vals):
        if rd is None or rv is None:
            dropped += 1
            continue
        if (isinstance(rd, float) and math.isnan(rd)) or (isinstance(rv, float) and math.isnan(rv)):
            dropped += 1
            continue
        sd = str(rd).strip()
        sv = str(rv).strip()
        if not sd or not sv or cfg.is_missing_token(sd, date_col) or cfg.is_missing_token(sv, value_col):
            dropped += 1
            continue
        ts = pd.to_datetime(sd, errors="coerce", format=explicit_fmt) if explicit_fmt else pd.to_datetime(sd, errors="coerce", format="mixed")
        if pd.isna(ts):
            dropped += 1
            continue
        num_res = parse_numeric_auditable(sv, config=cfg)
        if not (num_res.is_valid and isinstance(num_res.parsed_value, (int, float)) and math.isfinite(float(num_res.parsed_value))):
            dropped += 1
            continue
        parsed_dates.append(ts)
        parsed_vals.append(float(num_res.parsed_value))

    n = len(parsed_vals)
    warnings: list[str] = []
    if dropped > 0:
        warnings.append(f"Excluded {dropped} incomplete or unparseable (date, value) observation(s); effective n={n}.")

    if n < 4:
        return make_result(
            "time_series_trend",
            {"date_col": date_col, "value_col": value_col},
            {},
            n,
            {},
            warnings=warnings,
            errors=[f"At least 4 valid (date, value) pairs are required for trend analysis (got {n})."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    ts_df = pd.DataFrame({"date": parsed_dates, "value": parsed_vals}).sort_values("date").reset_index(drop=True)
    t0 = ts_df["date"].iloc[0]
    days = (ts_df["date"] - t0).dt.total_seconds().values / 86400.0
    y = ts_df["value"].values

    if np.all(days == days[0]):
        return make_result(
            "time_series_trend",
            {"date_col": date_col, "value_col": value_col},
            {},
            n,
            {},
            warnings=warnings,
            errors=["All timestamps are identical; temporal trend cannot be estimated."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    if np.all(y == y[0]):
        return make_result(
            "time_series_trend",
            {"date_col": date_col, "value_col": value_col},
            {},
            n,
            {
                "date_col": date_col,
                "value_col": value_col,
                "start_date": ts_df["date"].iloc[0].isoformat(),
                "end_date": ts_df["date"].iloc[-1].isoformat(),
                "trend_direction": "flat",
                "slope_per_day": 0.0,
                "r_squared": 0.0,
                "p_value": 1.0,
            },
            warnings=warnings + ["Value column is constant over time."],
            evidence_strength="none",
        )

    lin = stats.linregress(days, y)
    rho, sp_p = stats.spearmanr(days, y)
    slope = float(lin.slope)
    r2 = float(lin.rvalue ** 2)
    pval = float(lin.pvalue)

    start_val = float(y[0])
    end_val = float(y[-1])
    abs_change = end_val - start_val
    pct_change = (abs_change / abs(start_val) * 100.0) if abs(start_val) > 1e-12 else None

    if pval >= 0.05 and float(sp_p) >= 0.05:
        direction = "no_significant_trend"
    elif slope > 0:
        direction = "increasing"
    elif slope < 0:
        direction = "decreasing"
    else:
        direction = "flat"

    return make_result(
        procedure_name="time_series_trend",
        input_references={"date_col": date_col, "value_col": value_col},
        parameters={},
        sample_size=n,
        outputs={
            "date_col": date_col,
            "value_col": value_col,
            "start_date": ts_df["date"].iloc[0].isoformat(),
            "end_date": ts_df["date"].iloc[-1].isoformat(),
            "duration_days": round(float(days[-1]), 2),
            "start_value": round(start_val, 6),
            "end_value": round(end_val, 6),
            "absolute_change": round(abs_change, 6),
            "percent_change": round(pct_change, 4) if pct_change is not None else None,
            "mean": round(float(np.mean(y)), 6),
            "slope_per_day": round(slope, 6),
            "r_squared": round(r2, 6),
            "p_value": round(pval, 6),
            "spearman_rho": round(float(rho), 6),
            "spearman_p_value": round(float(sp_p), 6),
            "trend_direction": direction,
        },
        warnings=warnings,
        evidence_strength="strong" if pval < 0.01 and r2 >= 0.3 else "moderate" if pval < 0.05 else "weak",
    )
