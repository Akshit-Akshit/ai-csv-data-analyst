"""Duplicate record and constant column detection."""

from __future__ import annotations

from ai_csv_data_analyst.profiler import DatasetProfile
from ai_csv_data_analyst.quality.quality_schemas import (
    QualityCategory,
    QualityIssue,
    QualitySeverity,
)


def detect_duplicates_and_constants(profile: DatasetProfile) -> list[QualityIssue]:
    """Detect exact duplicate rows and constant columns."""
    issues: list[QualityIssue] = []
    ov = profile.overview or {}
    summ = profile.summary or {}
    dup_excess = int(ov.get("excess_duplicate_rows", summ.get("duplicate_row_count", 0)))
    if dup_excess > 0 and profile.row_count > 0:
        pct = (dup_excess / profile.row_count) * 100.0
        issues.append(
            QualityIssue(
                issue_id="duplicate_rows",
                column=None,
                category=QualityCategory.DATA_WARNING,
                severity=QualitySeverity.WARNING if pct >= 5.0 else QualitySeverity.INFO,
                affected_count=dup_excess,
                affected_percentage=pct,
                evidence={
                    "excess_duplicate_rows": dup_excess,
                    "rows_in_duplicate_groups": ov.get("rows_in_duplicate_groups", dup_excess),
                },
                explanation=f"Dataset contains {dup_excess} excess duplicate row(s) ({pct:.2f}%).",
                recommended_action="Confirm whether duplicates represent repeated events or ingestion duplication before deduplicating.",
                safe_to_auto_apply=False,
            )
        )

    for name, col in sorted(profile.column_profiles.items()):
        if not col.is_empty and col.valid_count > 1 and col.distinct_count == 1:
            issues.append(
                QualityIssue(
                    issue_id=f"constant_col_{name}",
                    column=name,
                    category=QualityCategory.DATA_WARNING,
                    severity=QualitySeverity.INFO,
                    affected_count=col.valid_count,
                    affected_percentage=100.0,
                    evidence={"distinct_count": 1, "valid_count": col.valid_count},
                    explanation=f"Column '{name}' is constant (only 1 distinct valid value).",
                    recommended_action="Omit from variance, correlation, and regression analyses.",
                    safe_to_auto_apply=False,
                )
            )

    return issues
