"""Transparent Data-Quality Scoring and Assessment Entry Point."""

from __future__ import annotations

import pandas as pd

from ai_csv_data_analyst.profiler import DatasetProfile
from ai_csv_data_analyst.quality.duplicate_detector import detect_duplicates_and_constants
from ai_csv_data_analyst.quality.invalid_value_detector import detect_invalid_and_range_issues
from ai_csv_data_analyst.quality.missing_value_analyzer import analyze_missingness_and_sparsity
from ai_csv_data_analyst.quality.quality_schemas import (
    QualityCategory,
    QualityIssue,
    QualityReport,
    QualitySeverity,
)


def assess_data_quality(
    profile: DatasetProfile,
    df: pd.DataFrame | None = None,
    dataset_id: str | None = None,
) -> QualityReport:
    """
    Run context-aware data quality assessment and compute a transparent score.

    Separates data errors, warnings, statistical anomalies, and suspicious
    observations. Statistical anomalies do NOT penalize data-quality integrity
    as severely as genuine data errors.
    """
    ds_id = dataset_id or profile.provenance.get("file_sha256", "")[:12] or profile.file_path

    all_issues: list[QualityIssue] = []
    all_issues.extend(analyze_missingness_and_sparsity(profile))
    all_issues.extend(detect_duplicates_and_constants(profile))
    all_issues.extend(detect_invalid_and_range_issues(profile, df=df))

    errors = [i for i in all_issues if i.category == QualityCategory.DATA_ERROR]
    warnings = [i for i in all_issues if i.category == QualityCategory.DATA_WARNING]
    anomalies = [i for i in all_issues if i.category == QualityCategory.STATISTICAL_ANOMALY]
    suspicious = [i for i in all_issues if i.category == QualityCategory.SUSPICIOUS_OBSERVATION]

    # Transparent scoring: start at 100.0 and apply bounded, explained deductions
    completeness_penalty = 0.0
    if profile.column_count > 0:
        avg_missing = sum(c.missing_percentage for c in profile.column_profiles.values()) / profile.column_count
        completeness_penalty = min(30.0, avg_missing * 0.5)

    error_penalty = min(40.0, sum(10.0 if e.severity == QualitySeverity.ERROR else 4.0 for e in errors))
    warning_penalty = min(20.0, sum(3.0 if w.severity == QualitySeverity.WARNING else 1.0 for w in warnings))
    suspicious_penalty = min(10.0, len(suspicious) * 2.5)

    overall_score = max(0.0, round(100.0 - completeness_penalty - error_penalty - warning_penalty - suspicious_penalty, 2))

    breakdown = {
        "starting_score": 100.0,
        "completeness_penalty": round(completeness_penalty, 2),
        "data_error_penalty": round(error_penalty, 2),
        "data_warning_penalty": round(warning_penalty, 2),
        "suspicious_observation_penalty": round(suspicious_penalty, 2),
        "statistical_anomaly_penalty": 0.0,  # Outliers are surfaced, not penalized as errors
    }

    return QualityReport(
        dataset_id=ds_id,
        row_count=profile.row_count,
        column_count=profile.column_count,
        overall_score=overall_score,
        score_breakdown=breakdown,
        errors=errors,
        warnings=warnings,
        statistical_anomalies=anomalies,
        suspicious_observations=suspicious,
    )
