"""Ingestion validation helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ai_csv_data_analyst.diagnostics import AnomalySeverity, StructuralDiagnostic


def validate_ingestion(
    df: pd.DataFrame,
    diagnostics: list[StructuralDiagnostic],
    file_type: str,
) -> tuple[list[str], list[str]]:
    """
    Validate ingested DataFrame and structural diagnostics.
    Returns (warnings, errors).
    """
    warnings: list[str] = []
    errors: list[str] = []

    if file_type == "empty_file":
        warnings.append("CSV file is empty (0 bytes).")
    elif file_type == "whitespace_only":
        warnings.append("CSV file contains only whitespace.")
    elif file_type == "header_only":
        warnings.append("CSV file contains headers only (0 data rows).")

    for diag in diagnostics:
        if diag.severity == AnomalySeverity.ERROR:
            errors.append(diag.message)
        elif diag.severity == AnomalySeverity.WARNING:
            warnings.append(diag.message)

    if df.columns.duplicated().any():
        dups = [str(c) for c in df.columns[df.columns.duplicated()].unique()]
        warnings.append(f"Duplicate column names detected in DataFrame: {dups}")

    return warnings, errors
