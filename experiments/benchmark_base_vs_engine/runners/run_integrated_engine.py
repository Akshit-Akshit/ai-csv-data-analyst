"""
Configuration B: Qwen + Analytical Engine Runner.
Uses the actual AnalyticalSession with non-invasive wrapper instrumentation
to capture raw Qwen proposals BEFORE deterministic fallback as well as final results.
"""
from __future__ import annotations

import json
import time
from typing import Any

from ai_csv_data_analyst.intelligence.prompt_manager import BLUEPRINT_SELECTION_SYSTEM
from ai_csv_data_analyst.intelligence.structured_output_parser import parse_json_object
from ai_csv_data_analyst.orchestration.workflow_engine import AnalyticalSession


def run_integrated_case(
    case: dict[str, Any],
    session: AnalyticalSession,
    evidence_packet: dict[str, Any] | None = None,
    track: str = "track1",
) -> dict[str, Any]:
    """Run one case through AnalyticalSession (selective mode) and capture full telemetry."""
    # Clear result cache so timing & execution are genuinely measured per case
    session.result_cache._store.clear()

    # Non-invasive instrumentation wrapper on llm_client.chat_json
    captured_llm_calls: list[dict[str, Any]] = []
    orig_chat_json = session.llm_client.chat_json

    def wrapped_chat_json(system_prompt: str, user_prompt: str, json_mode: bool = True):
        resp = orig_chat_json(system_prompt, user_prompt, json_mode=json_mode)
        stage = "interpretation"
        if "statistical planner" in system_prompt.lower():
            stage = "planning"
        elif "explaining validated" in system_prompt.lower():
            stage = "explanation"
        captured_llm_calls.append({
            "stage": stage,
            "raw_content": resp.content,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "latency_ms": round(resp.latency_ms, 2),
        })
        return resp

    session.llm_client.chat_json = wrapped_chat_json
    try:
        if track == "track2" and evidence_packet is not None:
            # Track 2: Matched-evidence planning call using identical evidence packet
            catalog = session.registry.to_compact_catalog()
            user_prompt = json.dumps(
                {
                    "question": case["user_question"],
                    "evidence_packet": evidence_packet,
                    "candidate_blueprints": catalog[:6],
                },
                separators=(",", ":"),
            )
            t0 = time.perf_counter()
            resp = orig_chat_json(BLUEPRINT_SELECTION_SYSTEM, user_prompt, json_mode=True)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            try:
                parsed_plan = parse_json_object(resp.content)
            except Exception:
                parsed_plan = None
            return {
                "case_id": case["case_id"],
                "dataset_id": case["dataset_id"],
                "configuration": "integrated_engine",
                "track": "track2",
                "user_question": case["user_question"],
                "raw_qwen_response": resp.content,
                "parsed_raw_plan": parsed_plan,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.prompt_tokens + resp.completion_tokens,
                "inference_latency_ms": round(resp.latency_ms, 2),
                "total_workflow_latency_ms": total_ms,
            }

        t0 = time.perf_counter()
        report = session.ask(case["user_question"], routing_mode="selective")
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    finally:
        session.llm_client.chat_json = orig_chat_json

    metrics = report["execution_metrics"]
    plan = report["plan"]
    analyses = report["analyses"]

    # Extract raw Qwen proposals prior to deterministic fallback
    raw_interp = next((c for c in captured_llm_calls if c["stage"] == "interpretation"), None)
    raw_plan_call = next((c for c in captured_llm_calls if c["stage"] == "planning"), None)

    parsed_raw_intent = None
    proposed_cols: list[str] = []
    if raw_interp:
        try:
            pi = parse_json_object(raw_interp["raw_content"])
            parsed_raw_intent = pi.get("intent")
            proposed_cols = list(pi.get("target_columns", []))
        except Exception:
            pass

    proposed_bp = None
    proposed_params: dict[str, Any] = {}
    if raw_plan_call:
        try:
            pp = parse_json_object(raw_plan_call["raw_content"])
            proposed_bp = pp.get("blueprint_id")
            proposed_params = pp.get("parameters", {}) if isinstance(pp.get("parameters"), dict) else {}
        except Exception:
            pass

    fallback_triggered = bool(metrics.get("slm_invoked")) and plan.get("source") == "deterministic"
    fallback_changed_plan = fallback_triggered and (
        proposed_bp != (plan["steps"][0]["blueprint_id"] if plan.get("steps") else None)
    )

    return {
        "case_id": case["case_id"],
        "dataset_id": case["dataset_id"],
        "configuration": "integrated_engine",
        "track": "track1",
        "fits_4k_context": case.get("fits_4k_context", False),
        "user_question": case["user_question"],
        "slm_invoked": bool(metrics.get("slm_invoked")),
        "routing_reason": metrics.get("routing_reason", ""),
        "raw_qwen_calls": captured_llm_calls,
        "parsed_model_intent": parsed_raw_intent,
        "proposed_columns": proposed_cols,
        "proposed_blueprint": proposed_bp,
        "proposed_parameters": proposed_params,
        "plan_decision": plan.get("decision"),
        "plan_source": plan.get("source"),
        "fallback_triggered": fallback_triggered,
        "fallback_changed_plan": fallback_changed_plan,
        "executed_blueprints": [a.get("blueprint_id") for a in analyses],
        "executed_parameters": [a.get("parameters") for a in analyses],
        "execution_statuses": [a.get("status") for a in analyses],
        "result_validation_statuses": [a.get("validation", {}).get("status") for a in analyses],
        "analyses": analyses,
        "visualizations": report.get("visualizations", []),
        "quality_summary": report.get("quality_summary", {}),
        "final_explanation": report.get("explanation", {}),
        "prompt_tokens": metrics.get("prompt_tokens", 0),
        "completion_tokens": metrics.get("completion_tokens", 0),
        "total_tokens": metrics.get("total_tokens", 0),
        "inference_latency_ms": metrics.get("llm_latency_ms", 0.0),
        "python_execution_ms": metrics.get("python_execution_ms", 0.0),
        "total_workflow_latency_ms": total_ms,
    }
