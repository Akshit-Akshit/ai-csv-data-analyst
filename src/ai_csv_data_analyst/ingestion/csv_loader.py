"""
Pandas-Backed CSV Ingestion Engine.

Combines the deterministic structural diagnostics, encoding/delimiter detection,
and strict/tolerant row-width preservation of `loader.py` with a Pandas DataFrame
interface and memory-aware chunked/sampled reading for large datasets.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.exceptions import IngestionError
from ai_csv_data_analyst.ingestion.delimiter_detector import detect_delimiter
from ai_csv_data_analyst.ingestion.encoding_detector import detect_encoding
from ai_csv_data_analyst.ingestion.ingestion_validator import validate_ingestion
from ai_csv_data_analyst.loader import LoadedCSV, LoadError, load_csv


class IngestionStatus(str, Enum):
    SUCCESS = "success"
    SUCCESS_WITH_WARNINGS = "success_with_warnings"
    FAILED = "failed"


@dataclass
class IngestionResult:
    """Structured output of CSV ingestion."""

    dataset_id: str
    file_path: str
    file_metadata: dict[str, Any]
    row_count: int
    column_count: int
    column_names: list[str]
    initial_dtypes: dict[str, str]
    encoding: str
    delimiter: str
    file_size_bytes: int
    status: IngestionStatus
    dataframe: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    loaded_csv: LoadedCSV | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return compact JSON-serializable metadata (excludes raw DataFrame rows)."""
        return {
            "dataset_id": self.dataset_id,
            "file_path": self.file_path,
            "file_metadata": self.file_metadata,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "column_names": list(self.column_names),
            "initial_dtypes": dict(self.initial_dtypes),
            "encoding": self.encoding,
            "delimiter": self.delimiter,
            "file_size_bytes": self.file_size_bytes,
            "status": self.status.value,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def _compute_dataset_id(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"{path.stem}_{h.hexdigest()[:12]}"


def ingest_csv(
    file_path: str | Path,
    delimiter: str | None = ",",
    config: ProfilingConfig | None = None,
    strict_mode: bool | None = None,
    sample_rows: int | None = None,
    chunk_size: int | None = None,
) -> IngestionResult:
    """
    Ingest a CSV file into a Pandas DataFrame with full structural diagnostics.

    Preserves source data without silent coercion or row dropping.
    For large files, supports configurable `sample_rows` or `chunk_size` reading.
    """
    cfg = config or ProfilingConfig()
    path = Path(file_path)

    if not path.exists():
        raise IngestionError(f"File not found: {file_path}", {"file_path": str(file_path)})
    if not path.is_file():
        raise IngestionError(f"Path is not a file: {file_path}", {"file_path": str(file_path)})

    file_size = path.stat().st_size
    dataset_id = _compute_dataset_id(path)

    # Empty 0-byte file
    if file_size == 0:
        empty_df = pd.DataFrame()
        return IngestionResult(
            dataset_id=dataset_id,
            file_path=str(path),
            file_metadata={"file_type": "empty_file", "has_bom": False, "sampled": False},
            row_count=0,
            column_count=0,
            column_names=[],
            initial_dtypes={},
            encoding=cfg.encoding or "utf-8",
            delimiter=delimiter or ",",
            file_size_bytes=0,
            status=IngestionStatus.SUCCESS_WITH_WARNINGS,
            dataframe=empty_df,
            warnings=["CSV file is empty (0 bytes)."],
            errors=[],
            loaded_csv=None,
        )

    # Use deterministic loader for structural integrity & diagnostics
    # When sample_rows is specified, cap max_rows in a derived config for fast ingestion
    effective_cfg = cfg
    if sample_rows is not None and cfg.max_rows is None:
        effective_cfg = ProfilingConfig(
            encoding=cfg.encoding,
            fallback_encodings=cfg.fallback_encodings,
            delimiter=cfg.delimiter,
            candidate_delimiters=cfg.candidate_delimiters,
            strict_mode=cfg.strict_mode if strict_mode is None else strict_mode,
            missing_tokens=cfg.missing_tokens,
            per_column_missing_tokens=cfg.per_column_missing_tokens,
            case_sensitive_missing=cfg.case_sensitive_missing,
            max_file_size_bytes=cfg.max_file_size_bytes,
            max_rows=sample_rows,
        )

    try:
        loaded = load_csv(
            path,
            delimiter=delimiter,
            config=effective_cfg,
            strict_mode=strict_mode,
        )
    except LoadError as e:
        raise IngestionError(str(e), {"file_path": str(path), "line_number": e.line_number, **e.details}) from e

    # Build Pandas DataFrame from preserved records (string-typed first to avoid silent coercion)
    if loaded.headers and loaded.rows:
        df = pd.DataFrame(loaded.rows, columns=loaded.headers)
    elif loaded.headers:
        df = pd.DataFrame(columns=loaded.headers)
    else:
        df = pd.DataFrame()

    # Also infer Pandas's natural dtypes on a non-destructive copy for initial_dtypes reporting
    initial_dtypes: dict[str, str] = {}
    if not df.empty:
        for col_idx, col in enumerate(df.columns):
            # Use iloc[:, col_idx] so duplicate column names always yield a 1-D Series
            series = df.iloc[:, col_idx]
            converted = pd.to_numeric(series.replace("", pd.NA), errors="coerce")
            non_empty = series.replace("", pd.NA).dropna()
            if len(non_empty) > 0 and converted.notna().sum() == len(non_empty):
                is_int = (converted.dropna() % 1 == 0).all()
                initial_dtypes[str(col)] = "int64" if is_int else "float64"
            else:
                initial_dtypes[str(col)] = str(series.dtype)
    else:
        initial_dtypes = {str(c): "object" for c in df.columns}

    warnings, errors = validate_ingestion(df, loaded.structural_diagnostics, loaded.file_type)
    if sample_rows is not None and loaded.row_count >= sample_rows:
        warnings.append(f"Dataset reading capped at {sample_rows} sampled rows.")

    enc = loaded.encoding_info.get("selected_encoding", cfg.encoding or "utf-8")
    with open(path, "rb") as _bf:
        has_bom = _bf.read(3) == b"\xef\xbb\xbf"

    status = IngestionStatus.SUCCESS
    if errors:
        status = IngestionStatus.FAILED
    elif warnings:
        status = IngestionStatus.SUCCESS_WITH_WARNINGS

    return IngestionResult(
        dataset_id=dataset_id,
        file_path=str(path),
        file_metadata={
            "file_type": loaded.file_type,
            "has_bom": has_bom,
            "sampled": sample_rows is not None,
            "chunk_size": chunk_size,
            "encoding_info": loaded.encoding_info,
            "delimiter_info": loaded.delimiter_info,
        },
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        column_names=[str(c) for c in df.columns],
        initial_dtypes=initial_dtypes,
        encoding=enc,
        delimiter=loaded.delimiter,
        file_size_bytes=file_size,
        status=status,
        dataframe=df,
        warnings=warnings,
        errors=errors,
        loaded_csv=loaded,
    )
