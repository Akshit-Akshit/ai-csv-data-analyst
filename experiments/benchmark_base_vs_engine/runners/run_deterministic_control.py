"""
Configuration C: Deterministic Analytical Engine Only (Diagnostic Control).
"""
from __future__ import annotations

import time
from typing import Any

from ai_csv_data_analyst.orchestration.workflow_engine import AnalyticalSession


def run_deterministic_case(case: dict[str, Any], session: AnalyticalSession) -> dict[str, Any]:
    session.result_cache._store.clear()
    t0 = time.perf_counter()
    report = session.ask(case["user_question"], routing_mode="deterministic")
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    plan = report["plan"]
    analyses = report["analyses"]
    return {
        "case_id": case["case_id"],
        "dataset_id": case["dataset_id"],
        "configuration": "deterministic_control",
        "track": "track1",
        "user_question": case["user_question"],
        "plan_decision": plan.get("decision"),
        "executed_blueprints": [a.get("blueprint_id") for a in analyses],
        "executed_parameters": [a.get("parameters") for a in analyses],
        "execution_statuses": [a.get("status") for a in analyses],
        "result_validation_statuses": [a.get("validation", {}).get("status") for a in analyses],
        "analyses": analyses,
        "visualizations": report.get("visualizations", []),
        "quality_summary": report.get("quality_summary", {}),
        "final_explanation": report.get("explanation", {}),
        "total_tokens": 0,
        "inference_latency_ms": 0.0,
        "total_workflow_latency_ms": total_ms,
    }
