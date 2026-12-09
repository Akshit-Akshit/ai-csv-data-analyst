"""Unit tests for Pandas-backed ingestion and extended semantic profiling."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_csv_data_analyst.core.exceptions import IngestionError
from ai_csv_data_analyst.ingestion import IngestionStatus, ingest_csv
from ai_csv_data_analyst.profiling import (
    ExtendedSemanticType,
    build_compact_profile,
    profile_dataset,
)


def test_ingest_bom_semicolon_and_currency(tmp_path: Path) -> None:
    p = tmp_path / "sales.csv"
    p.write_text("\ufeffid;price;is_active\n1;$1,200.50;1\n2;$850.00;0\n3;$900.00;1\n", encoding="utf-8")

    res = ingest_csv(p, delimiter="auto")
    assert res.status in (IngestionStatus.SUCCESS, IngestionStatus.SUCCESS_WITH_WARNINGS)
    assert res.delimiter == ";"
    assert res.file_metadata["has_bom"] is True
    assert res.row_count == 3
    assert res.column_names == ["id", "price", "is_active"]


def test_ingest_empty_and_missing_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    res = ingest_csv(empty)
    assert res.row_count == 0
    assert res.status == IngestionStatus.SUCCESS_WITH_WARNINGS

    with pytest.raises(IngestionError):
        ingest_csv(tmp_path / "nonexistent.csv")


def test_ingest_sampling_cap(tmp_path: Path) -> None:
    p = tmp_path / "big.csv"
    lines = ["x,y"] + [f"{i},{i*2}" for i in range(100)]
    p.write_text("\n".join(lines), encoding="utf-8")

    res = ingest_csv(p, sample_rows=20)
    assert res.row_count == 20
    assert res.file_metadata["sampled"] is True


def test_extended_semantic_classification_and_compact_profile(tmp_path: Path) -> None:
    p = tmp_path / "mixed_roles.csv"
    rows = ["patient_id,age,satisfaction_rating,const_col,binary_flag,two_val_num,region"]
    for i in range(1, 21):
        rows.append(f"{1000+i},{20+i},{(i % 5) + 1},SAME,{i % 2},{10 if i % 2 else 20},{'North' if i % 2 else 'South'}")
    p.write_text("\n".join(rows), encoding="utf-8")

    prof = profile_dataset(p)
    compact = build_compact_profile(prof)
    assert compact.columns["patient_id"].extended_type == ExtendedSemanticType.NUMERIC_IDENTIFIER.value
    assert compact.columns["age"].extended_type == ExtendedSemanticType.NUMERIC_MEASUREMENT.value
    assert compact.columns["satisfaction_rating"].extended_type == ExtendedSemanticType.ORDINAL.value
    assert compact.columns["const_col"].extended_type == ExtendedSemanticType.CONSTANT.value
    assert compact.columns["binary_flag"].extended_type == ExtendedSemanticType.BOOLEAN.value
    assert compact.columns["two_val_num"].extended_type == ExtendedSemanticType.BINARY.value

    overview = compact.to_overview_dict()
    assert overview["rows"] == 20
    assert "patient_id" in overview["identifier_candidates"]
