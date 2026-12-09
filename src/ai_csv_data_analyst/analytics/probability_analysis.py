"""Empirical, Conditional, and Parametric Probability Analysis."""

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


def _clean_categorical_series(df: pd.DataFrame, column: str, cfg: ProfilingConfig) -> list[str]:
    out: list[str] = []
    for val in df[column].tolist():
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        s = str(val).strip()
        if not s or cfg.is_missing_token(s, column):
            continue
        out.append(s)
    return out


def compute_empirical_probability(
    df: pd.DataFrame,
    column: str,
    operator: str,
    value: Any,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """
    Compute empirical probability P(column <op> value) from observed non-missing rows.
    Supported operators: '==', '!=', '>', '>=', '<', '<='.
    """
    if column not in df.columns:
        return make_result(
            "empirical_probability", {"column": column}, {"operator": operator, "value": value},
            0, {}, errors=[f"Column '{column}' not found."], status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    cfg = config or ProfilingConfig()

    if operator in {">", ">=", "<", "<="}:
        try:
            target = float(value)
            if not math.isfinite(target):
                raise ValueError("non-finite threshold")
        except (TypeError, ValueError):
            return make_result(
                "empirical_probability", {"column": column}, {"operator": operator, "value": value},
                0, {}, errors=[f"Operator '{operator}' requires a finite numeric threshold, got '{value}'."],
                status=ExecutionStatus.FAILED, evidence_strength="none",
            )
        clean = extract_clean_numeric(df, column, cfg)
        vals = clean.values
        n = len(vals)
        if n == 0:
            return make_result(
                "empirical_probability", {"column": column}, {"operator": operator, "value": value},
                0, {}, errors=["No valid numeric observations."], status=ExecutionStatus.FAILED, evidence_strength="none",
            )
        ops = {">": vals > target, ">=": vals >= target, "<": vals < target, "<=": vals <= target}
        matches = int(np.sum(ops[operator]))
    elif operator in {"==", "!="}:
        clean_vals = _clean_categorical_series(df, column, cfg)
        n = len(clean_vals)
        if n == 0:
            return make_result(
                "empirical_probability", {"column": column}, {"operator": operator, "value": value},
                0, {}, errors=["No valid observations."], status=ExecutionStatus.FAILED, evidence_strength="none",
            )
        target_str = str(value).strip()
        if not target_str or cfg.is_missing_token(target_str, column):
            return make_result(
                "empirical_probability", {"column": column}, {"operator": operator, "value": value},
                n, {}, errors=[f"Target value '{value}' is empty or a configured missing token."],
                status=ExecutionStatus.FAILED, evidence_strength="none",
            )
        matches = sum(1 for v in clean_vals if (v == target_str if operator == "==" else v != target_str))
    else:
        return make_result(
            "empirical_probability", {"column": column}, {"operator": operator, "value": value},
            0, {}, errors=[f"Unsupported operator '{operator}'."], status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    prob = matches / n
    return make_result(
        procedure_name="empirical_probability",
        input_references={"column": column},
        parameters={"operator": operator, "value": value},
        sample_size=n,
        outputs={
            "event": f"{column} {operator} {value}",
            "matching_count": matches,
            "total_valid": n,
            "probability": round(prob, 6),
            "percentage": round(prob * 100.0, 4),
        },
    )


def compute_conditional_probability(
    df: pd.DataFrame,
    target_col: str,
    target_val: Any,
    given_col: str,
    given_val: Any,
    config: ProfilingConfig | None = None,
) -> AnalysisResult:
    """Compute empirical P(target_col == target_val | given_col == given_val)."""
    if target_col not in df.columns or given_col not in df.columns:
        return make_result(
            "conditional_probability",
            {"target_col": target_col, "given_col": given_col},
            {"target_val": target_val, "given_val": given_val},
            0, {}, errors=["Target or given column not found."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    cfg = config or ProfilingConfig()
    t_target = str(target_val).strip()
    g_target = str(given_val).strip()
    if not t_target or not g_target or cfg.is_missing_token(t_target, target_col) or cfg.is_missing_token(g_target, given_col):
        return make_result(
            "conditional_probability",
            {"target_col": target_col, "given_col": given_col},
            {"target_val": target_val, "given_val": given_val},
            0, {}, errors=["Target or condition value cannot be empty or a missing token."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    pairs: list[tuple[str, str]] = []
    for rt, rg in zip(df[target_col].tolist(), df[given_col].tolist()):
        if rt is None or rg is None:
            continue
        if (isinstance(rt, float) and math.isnan(rt)) or (isinstance(rg, float) and math.isnan(rg)):
            continue
        st, sg = str(rt).strip(), str(rg).strip()
        if not st or not sg or cfg.is_missing_token(st, target_col) or cfg.is_missing_token(sg, given_col):
            continue
        pairs.append((st, sg))

    given_pairs = [p for p in pairs if p[1] == g_target]
    n_given = len(given_pairs)
    if n_given == 0:
        return make_result(
            "conditional_probability",
            {"target_col": target_col, "given_col": given_col},
            {"target_val": target_val, "given_val": given_val},
            0, {}, errors=[f"No observations satisfy condition {given_col} == {given_val}."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    both = sum(1 for st, _ in given_pairs if st == t_target)
    prob = both / n_given
    return make_result(
        procedure_name="conditional_probability",
        input_references={"target_col": target_col, "given_col": given_col},
        parameters={"target_val": target_val, "given_val": given_val},
        sample_size=n_given,
        outputs={
            "event": f"P({target_col}={target_val} | {given_col}={given_val})",
            "joint_count": both,
            "condition_count": n_given,
            "probability": round(prob, 6),
            "percentage": round(prob * 100.0, 4),
        },
    )


def compute_distribution_probability(
    distribution: str,
    x: float,
    params: dict[str, float],
    tail: str = "less_equal",
) -> AnalysisResult:
    """Compute CDF/SF probability for supported theoretical distributions."""
    dist_name = distribution.lower().strip()
    if tail not in {"less_equal", "greater"}:
        return make_result(
            "distribution_probability",
            {"distribution": dist_name},
            {"x": x, "params": params, "tail": tail},
            0, {}, errors=[f"Unsupported tail '{tail}'. Use 'less_equal' or 'greater'."],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    try:
        x_val = float(x)
        if not math.isfinite(x_val):
            raise ValueError("x must be finite")
        if dist_name == "normal":
            std = float(params["std"])
            if std <= 0:
                raise ValueError("normal std must be > 0")
            rv = stats.norm(loc=float(params["mean"]), scale=std)
        elif dist_name == "uniform":
            scale = float(params["scale"])
            if scale <= 0:
                raise ValueError("uniform scale must be > 0")
            rv = stats.uniform(loc=float(params["loc"]), scale=scale)
        elif dist_name == "exponential":
            scale = float(params["scale"])
            if scale <= 0:
                raise ValueError("exponential scale must be > 0")
            rv = stats.expon(scale=scale)
        elif dist_name == "poisson":
            lam = float(params["lambda"])
            if lam <= 0:
                raise ValueError("poisson lambda must be > 0")
            rv = stats.poisson(mu=lam)
        elif dist_name == "binomial":
            n_trials = int(params["n"])
            p = float(params["p"])
            if n_trials < 1 or not (0.0 <= p <= 1.0):
                raise ValueError("binomial requires n >= 1 and 0 <= p <= 1")
            rv = stats.binom(n=n_trials, p=p)
        else:
            return make_result(
                "distribution_probability",
                {"distribution": dist_name},
                {"x": x, "params": params, "tail": tail},
                0, {}, errors=[f"Unsupported distribution '{distribution}'."],
                status=ExecutionStatus.FAILED, evidence_strength="none",
            )
    except (KeyError, TypeError, ValueError) as e:
        return make_result(
            "distribution_probability",
            {"distribution": dist_name},
            {"x": x, "params": params, "tail": tail},
            0, {}, errors=[f"Invalid distribution parameter(s): {e}"],
            status=ExecutionStatus.FAILED, evidence_strength="none",
        )

    prob = float(rv.cdf(x_val)) if tail == "less_equal" else float(rv.sf(x_val))
    return make_result(
        procedure_name="distribution_probability",
        input_references={"distribution": dist_name},
        parameters={"x": x_val, "params": params, "tail": tail},
        sample_size=0,
        outputs={
            "distribution": dist_name,
            "x": x_val,
            "tail": tail,
            "probability": round(prob, 6),
        },
    )
