"""High-Level Group Comparison (automatically selects 2-group vs multi-group test)."""

from __future__ import annotations

import pandas as pd

from ai_csv_data_analyst.analytics.hypothesis_testing import (
    run_independent_t_test,
    run_one_way_anova,
)
from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus
from ai_csv_data_analyst.statistics.statistical_validation import make_result


def compare_groups(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    alpha: float = 0.05,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """Compare a numeric variable across 2+ groups using the appropriate test."""
    if value_col not in df.columns or group_col not in df.columns:
        raise KeyError("Specified value or group column not found.")

    groups = [g for g in df[group_col].dropna().astype(str).str.strip().unique() if g != ""]
    if len(groups) < 2:
        return make_result(
            "group_comparison", {"value_col": value_col, "group_col": group_col}, {"alpha": alpha},
            0, {}, errors=[f"Need at least 2 groups to compare (found {len(groups)})."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )
    if len(groups) == 2:
        return run_independent_t_test(df, value_col, group_col, alpha=alpha, config=config)
    return run_one_way_anova(df, value_col, group_col, alpha=alpha, config=config)
