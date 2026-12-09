"""Cross-Tabulation and Categorical Association Analysis."""

from __future__ import annotations

import pandas as pd

from ai_csv_data_analyst.core.schemas import AnalysisResult
from ai_csv_data_analyst.statistics.correlation_analysis import compute_categorical_association


def analyze_crosstab(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    max_categories: int = 15,
) -> AnalysisResult:
    """Compute cross-tabulation counts and Cramér's V association."""
    res = compute_categorical_association(df, col_x, col_y)
    if col_x in df.columns and col_y in df.columns:
        sub = df[[col_x, col_y]].dropna()
        ct = pd.crosstab(sub[col_x].astype(str), sub[col_y].astype(str))
        if ct.shape[0] <= max_categories and ct.shape[1] <= max_categories:
            res.outputs["crosstab"] = {str(k): {str(ck): int(cv) for ck, cv in row.items()} for k, row in ct.to_dict(orient="index").items()}
        else:
            res.warnings.append(f"Cross-tabulation table ({ct.shape[0]}x{ct.shape[1]}) omitted due to size > {max_categories}.")
    return res
