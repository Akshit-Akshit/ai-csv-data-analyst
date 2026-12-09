"""Context-aware range, invalid value, and statistical anomaly detection."""

from __future__ import annotations

import re

import pandas as pd

from ai_csv_data_analyst.parser import parse_numeric_auditable
from ai_csv_data_analyst.profiler import DatasetProfile
from ai_csv_data_analyst.quality.quality_schemas import (
    QualityCategory,
    QualityIssue,
    QualitySeverity,
)

_AGE_NAME_RE = re.compile(r"(^age$|_age$|^age_|patient_age|customer_age|user_age)", re.IGNORECASE)
_PCT_NAME_RE = re.compile(r"(pct|percent|percentage|rate_pct|share_pct)", re.IGNORECASE)


def detect_invalid_and_range_issues(
    profile: DatasetProfile,
    df: pd.DataFrame | None = None,
) -> list[QualityIssue]:
    """
    Detect invalid values, mixed types, context-aware range violations
    (e.g. negative age, out-of-bounds percentage), and surface statistical
    outliers separately from data errors.
    """
    issues: list[QualityIssue] = []
    total_rows = max(1, profile.row_count)

    for name, col in sorted(profile.column_profiles.items()):
        # 1. Invalid values from invariant accounting
        vc = col.value_counts
        if vc and vc.invalid_count > 0:
            pct = (vc.invalid_count / max(1, vc.source_cell_count)) * 100.0
            issues.append(
                QualityIssue(
                    issue_id=f"invalid_values_{name}",
                    column=name,
                    category=QualityCategory.DATA_ERROR,
                    severity=QualitySeverity.ERROR if pct >= 5.0 else QualitySeverity.WARNING,
                    affected_count=vc.invalid_count,
                    affected_percentage=pct,
                    evidence={"invalid_count": vc.invalid_count, "physical_type": col.physical_type},
                    explanation=f"Column '{name}' contains {vc.invalid_count} value(s) that failed {col.physical_type} parsing/validation.",
                    recommended_action="Inspect invalid tokens (e.g. NaN, Inf, malformed dates, or mixed text) before numeric aggregation.",
                    safe_to_auto_apply=False,
                )
            )

        # 2. Mixed-type detection
        if col.inferred_type == "mixed":
            issues.append(
                QualityIssue(
                    issue_id=f"mixed_type_{name}",
                    column=name,
                    category=QualityCategory.DATA_WARNING,
                    severity=QualitySeverity.WARNING,
                    affected_count=col.valid_count,
                    affected_percentage=100.0,
                    evidence={"inferred_type": "mixed", "physical_type": col.physical_type},
                    explanation=f"Column '{name}' contains mixed data types or inconsistent formatting.",
                    recommended_action="Standardize value formatting or parse explicitly before quantitative analysis.",
                    safe_to_auto_apply=False,
                )
            )

        # 3. Context-aware numeric range checks
        if col.numeric_stats and df is not None and name in df.columns:
            parsed_vals: list[float] = []
            for raw in df[name].tolist():
                res = parse_numeric_auditable(str(raw) if raw is not None else "")
                if res.is_valid and isinstance(res.parsed_value, (int, float)):
                    parsed_vals.append(float(res.parsed_value))

            if parsed_vals:
                if _AGE_NAME_RE.search(name):
                    neg_ages = [v for v in parsed_vals if v < 0 or v > 130]
                    if neg_ages:
                        issues.append(
                            QualityIssue(
                                issue_id=f"invalid_age_range_{name}",
                                column=name,
                                category=QualityCategory.DATA_ERROR,
                                severity=QualitySeverity.ERROR,
                                affected_count=len(neg_ages),
                                affected_percentage=(len(neg_ages) / total_rows) * 100.0,
                                evidence={"sample_invalid_values": neg_ages[:5]},
                                explanation=f"Age column '{name}' contains {len(neg_ages)} implausible value(s) (<0 or >130).",
                                recommended_action="Verify and filter or correct impossible age records.",
                                safe_to_auto_apply=False,
                            )
                        )

                if _PCT_NAME_RE.search(name):
                    bad_pcts = [v for v in parsed_vals if v < 0 or v > 100]
                    if bad_pcts:
                        issues.append(
                            QualityIssue(
                                issue_id=f"suspicious_pct_range_{name}",
                                column=name,
                                category=QualityCategory.SUSPICIOUS_OBSERVATION,
                                severity=QualitySeverity.WARNING,
                                affected_count=len(bad_pcts),
                                affected_percentage=(len(bad_pcts) / total_rows) * 100.0,
                                evidence={"sample_values": bad_pcts[:5]},
                                explanation=f"Percentage column '{name}' has {len(bad_pcts)} value(s) outside [0, 100].",
                                recommended_action="Check whether values represent growth rates (>100%) or data-entry errors.",
                                safe_to_auto_apply=False,
                            )
                        )

        # 4. Statistical outliers (kept distinct from data errors)
        if col.outlier_stats and col.outlier_stats.get("candidate_count", 0) > 0:
            oc = int(col.outlier_stats["candidate_count"])
            pct = (oc / max(1, col.valid_count)) * 100.0
            issues.append(
                QualityIssue(
                    issue_id=f"iqr_outliers_{name}",
                    column=name,
                    category=QualityCategory.STATISTICAL_ANOMALY,
                    severity=QualitySeverity.INFO,
                    affected_count=oc,
                    affected_percentage=pct,
                    evidence={
                        "lower_fence": col.outlier_stats.get("lower_bound"),
                        "upper_fence": col.outlier_stats.get("upper_bound"),
                        "method": "tukey_iqr_1.5",
                    },
                    explanation=f"Column '{name}' has {oc} statistical outlier candidate(s) outside Tukey 1.5*IQR fences.",
                    recommended_action="Investigate extreme values; do not remove unless confirmed as measurement/entry errors.",
                    safe_to_auto_apply=False,
                )
            )

    return issues
