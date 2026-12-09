"""Structured schemas for data quality issues and transparent scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class QualitySeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class QualityCategory(str, Enum):
    DATA_ERROR = "data_quality_error"
    DATA_WARNING = "data_quality_warning"
    STATISTICAL_ANOMALY = "statistical_anomaly"
    SUSPICIOUS_OBSERVATION = "suspicious_observation"


@dataclass
class QualityIssue:
    """Detailed, actionable data-quality issue record."""

    issue_id: str
    column: str | None
    category: QualityCategory
    severity: QualitySeverity
    affected_count: int
    affected_percentage: float
    evidence: dict[str, Any] = field(default_factory=dict)
    explanation: str = ""
    recommended_action: str = ""
    safe_to_auto_apply: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_id": self.issue_id,
            "column": self.column,
            "category": self.category.value,
            "severity": self.severity.value,
            "affected_count": self.affected_count,
            "affected_percentage": round(self.affected_percentage, 4),
            "evidence": self.evidence,
            "explanation": self.explanation,
            "recommended_action": self.recommended_action,
            "safe_to_auto_apply": self.safe_to_auto_apply,
        }


@dataclass
class QualityReport:
    """Complete data-quality report with separated issue categories and transparent score."""

    dataset_id: str
    row_count: int
    column_count: int
    overall_score: float  # 0.0 to 100.0
    score_breakdown: dict[str, Any] = field(default_factory=dict)
    errors: list[QualityIssue] = field(default_factory=list)
    warnings: list[QualityIssue] = field(default_factory=list)
    statistical_anomalies: list[QualityIssue] = field(default_factory=list)
    suspicious_observations: list[QualityIssue] = field(default_factory=list)

    @property
    def all_issues(self) -> list[QualityIssue]:
        return (
            self.errors
            + self.warnings
            + self.statistical_anomalies
            + self.suspicious_observations
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "overall_score": round(self.overall_score, 2),
            "score_breakdown": self.score_breakdown,
            "counts": {
                "errors": len(self.errors),
                "warnings": len(self.warnings),
                "statistical_anomalies": len(self.statistical_anomalies),
                "suspicious_observations": len(self.suspicious_observations),
            },
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
            "statistical_anomalies": [i.to_dict() for i in self.statistical_anomalies],
            "suspicious_observations": [i.to_dict() for i in self.suspicious_observations],
        }
