"""Unit tests for context-aware data quality assessment."""

from __future__ import annotations

from pathlib import Path

from ai_csv_data_analyst.ingestion import ingest_csv
from ai_csv_data_analyst.profiling import profile_dataset
from ai_csv_data_analyst.quality import QualityCategory, assess_data_quality


def test_quality_engine_detects_errors_warnings_and_separates_outliers(tmp_path: Path) -> None:
    p = tmp_path / "quality.csv"
    lines = [
        "id,age,discount_pct,sparse_note,const_col",
        "1,25,10,,A",
        "2,-5,15,,A",
        "3,30,120,,A",
        "4,28,20,,A",
        "5,27,15,,A",
        "6,29,12,,A",
        "7,26,18,,A",
        "8,24,14,,A",
        "9,250,11,,A",  # age=250 is invalid age (>130) & outlier
        "9,250,11,,A",  # duplicate row
    ]
    p.write_text("\n".join(lines), encoding="utf-8")

    ing = ingest_csv(p)
    prof = profile_dataset(p)
    report = assess_data_quality(prof, df=ing.dataframe)

    error_ids = {e.issue_id for e in report.errors}
    warning_ids = {w.issue_id for w in report.warnings}
    suspicious_ids = {s.issue_id for s in report.suspicious_observations}
    anomaly_ids = {a.issue_id for a in report.statistical_anomalies}

    assert "invalid_age_range_age" in error_ids
    assert "suspicious_pct_range_discount_pct" in suspicious_ids
    assert "empty_col_sparse_note" in warning_ids
    assert "constant_col_const_col" in warning_ids
    assert "duplicate_rows" in warning_ids
    assert "iqr_outliers_age" in anomaly_ids
    assert 0.0 <= report.overall_score <= 100.0
    assert report.score_breakdown["statistical_anomaly_penalty"] == 0.0
