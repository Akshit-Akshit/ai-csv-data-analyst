"""Correlation and Association Analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus
from ai_csv_data_analyst.statistics.statistical_validation import (
    extract_clean_pair,
    make_result,
)


def compute_correlation(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    method: str = "pearson",
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """
    Compute Pearson, Spearman, or Kendall correlation between two numeric columns.
    Distinguishes descriptive association from causation.
    """
    method_norm = method.lower().strip()
    if method_norm not in {"pearson", "spearman", "kendall"}:
        raise ValueError(f"Unsupported correlation method '{method}'. Use pearson, spearman, or kendall.")

    x, y, total, dropped = extract_clean_pair(df, col_x, col_y, config)
    n = int(len(x))
    warnings: list[str] = []
    if dropped > 0:
        warnings.append(f"Pairwise deletion excluded {dropped} row(s); effective n={n}.")

    if n < 3:
        return make_result(
            procedure_name=f"{method_norm}_correlation",
            input_references={"col_x": col_x, "col_y": col_y},
            parameters={"method": method_norm},
            sample_size=n,
            outputs={},
            warnings=warnings,
            errors=[f"At least 3 complete pairs are required for correlation (got {n})."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    if np.all(x == x[0]) or np.all(y == y[0]):
        return make_result(
            procedure_name=f"{method_norm}_correlation",
            input_references={"col_x": col_x, "col_y": col_y},
            parameters={"method": method_norm},
            sample_size=n,
            outputs={},
            warnings=warnings,
            errors=["One or both columns are constant; correlation is undefined."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    if method_norm == "pearson":
        coef, pval = stats.pearsonr(x, y)
    elif method_norm == "spearman":
        coef, pval = stats.spearmanr(x, y)
    else:
        coef, pval = stats.kendalltau(x, y)

    coef_f = float(coef)
    pval_f = float(pval)
    abs_c = abs(coef_f)
    strength = "negligible" if abs_c < 0.1 else "weak" if abs_c < 0.3 else "moderate" if abs_c < 0.7 else "strong"

    return make_result(
        procedure_name=f"{method_norm}_correlation",
        input_references={"col_x": col_x, "col_y": col_y, "total_rows": total},
        parameters={"method": method_norm},
        sample_size=n,
        outputs={
            "col_x": col_x,
            "col_y": col_y,
            "method": method_norm,
            "correlation": round(coef_f, 6),
            "p_value": round(pval_f, 6),
            "r_squared": round(coef_f ** 2, 6) if method_norm == "pearson" else None,
            "strength": strength,
            "direction": "positive" if coef_f > 0 else "negative" if coef_f < 0 else "none",
            "causation_note": "Correlation measures statistical association only and does not imply causation.",
        },
        warnings=warnings,
        evidence_strength="strong" if pval_f < 0.01 and n >= 30 else "moderate" if pval_f < 0.05 else "weak",
    )


def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "pearson",
    exclude_columns: set[str] | None = None,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """Compute a pairwise correlation matrix while excluding identifier/constant columns."""
    excl = exclude_columns or set()
    selected = [c for c in columns if c not in excl and c in df.columns]
    if len(selected) < 2:
        return make_result(
            procedure_name="correlation_matrix",
            input_references={"columns": selected},
            parameters={"method": method},
            sample_size=len(df),
            outputs={},
            errors=["At least 2 non-identifier numeric columns are required for a correlation matrix."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    matrix: dict[str, dict[str, float | None]] = {c: {} for c in selected}
    top_pairs: list[dict[str, Any]] = []

    for i, c1 in enumerate(selected):
        matrix[c1][c1] = 1.0
        for c2 in selected[i + 1 :]:
            res = compute_correlation(df, c1, c2, method=method, config=config)
            if res.status == ExecutionStatus.SUCCESS:
                val = res.outputs["correlation"]
                matrix[c1][c2] = val
                matrix[c2][c1] = val
                top_pairs.append({
                    "col_x": c1,
                    "col_y": c2,
                    "correlation": val,
                    "p_value": res.outputs["p_value"],
                    "n": res.sample_size,
                })
            else:
                matrix[c1][c2] = None
                matrix[c2][c1] = None

    top_pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)

    return make_result(
        procedure_name="correlation_matrix",
        input_references={"columns": selected},
        parameters={"method": method},
        sample_size=len(df),
        outputs={
            "method": method,
            "columns": selected,
            "matrix": matrix,
            "top_pairs": top_pairs[:15],
        },
    )


def compute_categorical_association(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
) -> AnalysisResult:
    """Compute Cramér's V and Chi-square association between two categorical columns."""
    if col_x not in df.columns or col_y not in df.columns:
        raise KeyError(f"Column(s) not found: {col_x}, {col_y}")

    sub = df[[col_x, col_y]].dropna()
    sub = sub[(sub[col_x].astype(str).str.strip() != "") & (sub[col_y].astype(str).str.strip() != "")]
    n = int(len(sub))
    if n < 5:
        return make_result(
            procedure_name="categorical_association",
            input_references={"col_x": col_x, "col_y": col_y},
            parameters={},
            sample_size=n,
            outputs={},
            errors=[f"Insufficient complete observations ({n}) for categorical association."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    ct = pd.crosstab(sub[col_x], sub[col_y])
    chi2, pval, dof, expected = stats.chi2_contingency(ct, correction=False)
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = float(math.sqrt(chi2 / (n * min_dim))) if min_dim > 0 and n > 0 else 0.0

    low_expected = int((expected < 5).sum())
    warnings: list[str] = []
    if low_expected > 0:
        warnings.append(f"{low_expected} contingency cell(s) have expected count < 5; Chi-square approximation may be inaccurate.")

    return make_result(
        procedure_name="categorical_association",
        input_references={"col_x": col_x, "col_y": col_y},
        parameters={},
        sample_size=n,
        outputs={
            "col_x": col_x,
            "col_y": col_y,
            "chi2": round(float(chi2), 6),
            "p_value": round(float(pval), 6),
            "degrees_of_freedom": int(dof),
            "cramers_v": round(cramers_v, 6),
            "table_shape": list(ct.shape),
        },
        warnings=warnings,
    )
