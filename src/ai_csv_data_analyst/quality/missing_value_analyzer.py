"""Missing value and sparsity analysis."""

from __future__ import annotations

from ai_csv_data_analyst.profiler import DatasetProfile
from ai_csv_data_analyst.quality.quality_schemas import (
    QualityCategory,
    QualityIssue,
    QualitySeverity,
)


def analyze_missingness_and_sparsity(
    profile: DatasetProfile,
    high_missing_threshold: float = 30.0,
    extreme_sparsity_threshold: float = 80.0,
) -> list[QualityIssue]:
    """Identify high-missingness and extremely sparse columns without assuming 0 is missing."""
    issues: list[QualityIssue] = []
    total_rows = max(1, profile.row_count)

    for name, col in sorted(profile.column_profiles.items()):
        if col.is_empty:
            issues.append(
                QualityIssue(
                    issue_id=f"empty_col_{name}",
                    column=name,
                    category=QualityCategory.DATA_WARNING,
                    severity=QualitySeverity.WARNING,
                    affected_count=col.missing_count,
                    affected_percentage=100.0,
                    evidence={"missing_count": col.missing_count, "row_count": profile.row_count},
                    explanation=f"Column '{name}' has no valid non-missing values (100% missing).",
                    recommended_action="Exclude from statistical modeling unless absence itself is meaningful.",
                    safe_to_auto_apply=False,
                )
            )
            continue

        pct = col.missing_percentage
        if pct >= extreme_sparsity_threshold:
            issues.append(
                QualityIssue(
                    issue_id=f"sparse_col_{name}",
                    column=name,
                    category=QualityCategory.DATA_WARNING,
                    severity=QualitySeverity.WARNING,
                    affected_count=col.missing_count,
                    affected_percentage=pct,
                    evidence={"missing_count": col.missing_count, "valid_count": col.valid_count},
                    explanation=f"Column '{name}' is extremely sparse ({pct:.1f}% missing).",
                    recommended_action="Verify whether missingness is structural; avoid complete-case analysis across this column.",
                    safe_to_auto_apply=False,
                )
            )
        elif pct >= high_missing_threshold:
            issues.append(
                QualityIssue(
                    issue_id=f"high_missing_{name}",
                    column=name,
                    category=QualityCategory.DATA_WARNING,
                    severity=QualitySeverity.INFO,
                    affected_count=col.missing_count,
                    affected_percentage=pct,
                    evidence={"missing_count": col.missing_count, "row_count": total_rows},
                    explanation=f"Column '{name}' has substantial missing values ({pct:.1f}%).",
                    recommended_action="Report effective sample size (n) alongside any statistics for this column.",
                    safe_to_auto_apply=False,
                )
            )

    return issues
