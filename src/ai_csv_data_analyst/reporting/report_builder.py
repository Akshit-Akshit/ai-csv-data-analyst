"""Structured Reporting Subsystem."""

from __future__ import annotations

from typing import Any

from ai_csv_data_analyst.core.schemas import AnalysisResult
from ai_csv_data_analyst.quality.quality_schemas import QualityReport


def build_analysis_report(
    question: str,
    dataset_id: str,
    quality_report: QualityReport,
    results: list[AnalysisResult],
    explanation: dict[str, Any],
    metrics: dict[str, Any],
    visualizations: list[dict[str, Any]] | None = None,
    plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a complete, auditable analytical report dictionary."""
    report: dict[str, Any] = {
        "question": question,
        "dataset_id": dataset_id,
        "quality_summary": {
            "overall_score": quality_report.overall_score,
            "error_count": len(quality_report.errors),
            "warning_count": len(quality_report.warnings),
            "statistical_anomaly_count": len(quality_report.statistical_anomalies),
        },
        "analyses": [r.to_dict() for r in results],
        "visualizations": visualizations or [],
        "explanation": explanation,
        "execution_metrics": metrics,
    }
    if plan is not None:
        report["plan"] = plan
    return report
