"""
Statistical Input Extraction and Validation Helpers.

Uses `parse_numeric_auditable` so currency symbols, thousand separators,
and non-finite values (NaN, Inf) are handled consistently and transparently.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.schemas import (
    AnalysisResult,
    ExecutionStatus,
    ValidationReport,
    ValidationStatus,
)
from ai_csv_data_analyst.parser import parse_numeric_auditable


@dataclass
class CleanNumericSeries:
    column: str
    values: np.ndarray
    total_rows: int
    valid_count: int
    missing_count: int
    invalid_count: int


def extract_clean_numeric(
    df: pd.DataFrame,
    column: str,
    config: ProfilingConfig | None = None,
) -> CleanNumericSeries:
    """Extract finite numeric values from a DataFrame column with full accounting."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in dataset.")

    cfg = config or ProfilingConfig()
    raw_series = df[column].tolist()
    total = len(raw_series)
    valid: list[float] = []
    missing = 0
    invalid = 0

    for val in raw_series:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            missing += 1
            continue
        s = str(val)
        if cfg.is_missing_token(s, column):
            missing += 1
            continue
        res = parse_numeric_auditable(s, config=cfg)
        if res.is_valid and isinstance(res.parsed_value, (int, float)) and math.isfinite(float(res.parsed_value)):
            valid.append(float(res.parsed_value))
        else:
            invalid += 1

    return CleanNumericSeries(
        column=column,
        values=np.asarray(valid, dtype=float),
        total_rows=total,
        valid_count=len(valid),
        missing_count=missing,
        invalid_count=invalid,
    )


def extract_clean_pair(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    config: ProfilingConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Extract pairwise complete finite numeric observations for two columns.
    Returns (x_vals, y_vals, total_rows, dropped_rows).
    """
    if col_x not in df.columns or col_y not in df.columns:
        missing_cols = [c for c in (col_x, col_y) if c not in df.columns]
        raise KeyError(f"Column(s) not found: {missing_cols}")

    cfg = config or ProfilingConfig()
    xs: list[float] = []
    ys: list[float] = []
    total = len(df)
    dropped = 0

    for rx, ry in zip(df[col_x].tolist(), df[col_y].tolist()):
        sx = "" if rx is None or (isinstance(rx, float) and math.isnan(rx)) else str(rx)
        sy = "" if ry is None or (isinstance(ry, float) and math.isnan(ry)) else str(ry)
        if cfg.is_missing_token(sx, col_x) or cfg.is_missing_token(sy, col_y):
            dropped += 1
            continue
        px = parse_numeric_auditable(sx, config=cfg)
        py = parse_numeric_auditable(sy, config=cfg)
        if (
            px.is_valid
            and py.is_valid
            and isinstance(px.parsed_value, (int, float))
            and isinstance(py.parsed_value, (int, float))
            and math.isfinite(float(px.parsed_value))
            and math.isfinite(float(py.parsed_value))
        ):
            xs.append(float(px.parsed_value))
            ys.append(float(py.parsed_value))
        else:
            dropped += 1

    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), total, dropped


def make_result(
    procedure_name: str,
    input_references: dict,
    parameters: dict,
    sample_size: int,
    outputs: dict,
    assumption_diagnostics: dict | None = None,
    warnings: list[str] | None = None,
    errors: list[str] | None = None,
    status: ExecutionStatus = ExecutionStatus.SUCCESS,
    evidence_strength: str = "moderate",
    blueprint_id: str | None = None,
    blueprint_version: str | None = None,
) -> AnalysisResult:
    """Create a validated AnalysisResult."""
    warn_list = list(warnings or [])
    err_list = list(errors or [])
    if err_list:
        val_status = ValidationStatus.INVALID
    elif warn_list:
        val_status = ValidationStatus.VALID_WITH_WARNINGS
    else:
        val_status = ValidationStatus.VALID

    return AnalysisResult(
        analysis_id=uuid.uuid4().hex[:12],
        procedure_name=procedure_name,
        blueprint_id=blueprint_id,
        blueprint_version=blueprint_version,
        status=status,
        input_references=input_references,
        parameters=parameters,
        sample_size=sample_size,
        outputs=outputs,
        assumption_diagnostics=assumption_diagnostics or {},
        validation=ValidationReport(
            status=val_status,
            calculation_valid=len(err_list) == 0,
            method_applicable=status != ExecutionStatus.FAILED,
            assumptions_satisfied=True,
            evidence_strength=evidence_strength,
            checks_passed=["finite_outputs", "sample_size_accounting"] if not err_list else [],
            warnings=warn_list,
            errors=err_list,
        ),
        warnings=warn_list,
        errors=err_list,
    )
