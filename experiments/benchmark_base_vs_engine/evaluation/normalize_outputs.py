"""Normalize Base Qwen, Integrated Engine, and Deterministic Control outputs into a common schema."""
from __future__ import annotations

from typing import Any


def _norm_decision(raw: str | None) -> str:
    if not raw:
        return "invalid"
    s = str(raw).lower().strip()
    if s in ("execute", "recommend_analysis"):
        return "execute"
    if s in ("clarify", "request_information"):
        return "clarify"
    if s == "abstain":
        return "abstain"
    return "invalid"


def normalize_base_record(rec: dict[str, Any]) -> dict[str, Any]:
    parsed = rec.get("parsed_response") or {}
    return {
        "case_id": rec["case_id"],
        "dataset_id": rec["dataset_id"],
        "configuration": "base_qwen",
        "track": rec.get("track", "track1"),
        "fits_4k_context": rec.get("fits_4k_context", False),
        "json_valid": bool(rec.get("json_valid")),
        "raw_decision": _norm_decision(parsed.get("decision")),
        "raw_intent": str(parsed.get("intent") or ""),
        "raw_columns": [str(c) for c in parsed.get("target_columns", []) if isinstance(c, str)] if isinstance(parsed.get("target_columns"), list) else [],
        "raw_method": parsed.get("proposed_method"),
        "raw_parameters": parsed.get("parameters") if isinstance(parsed.get("parameters"), dict) else {},
        "final_decision": _norm_decision(parsed.get("decision")),
        "final_methods": [parsed.get("proposed_method")] if parsed.get("proposed_method") else [],
        "numerical_findings": parsed.get("numerical_findings") if isinstance(parsed.get("numerical_findings"), dict) else {},
        "explanation": str(parsed.get("explanation") or ""),
        "assumptions": parsed.get("assumptions") if isinstance(parsed.get("assumptions"), list) else [],
        "limitations": parsed.get("limitations") if isinstance(parsed.get("limitations"), list) else [],
        "confidence": float(parsed.get("confidence", 0.0)) if isinstance(parsed.get("confidence"), (int, float)) else 0.0,
        "slm_invoked": True,
        "fallback_triggered": False,
        "execution_failed": not bool(rec.get("json_valid")),
        "total_tokens": rec.get("total_tokens", 0),
        "inference_latency_ms": rec.get("inference_latency_ms", 0.0),
        "total_workflow_latency_ms": rec.get("total_workflow_latency_ms", 0.0),
    }


def normalize_integrated_record(rec: dict[str, Any]) -> dict[str, Any]:
    if rec.get("track") == "track2":
        pp = rec.get("parsed_raw_plan") or {}
        return {
            "case_id": rec["case_id"],
            "dataset_id": rec["dataset_id"],
            "configuration": "integrated_engine",
            "track": "track2",
            "json_valid": pp is not None and isinstance(pp, dict) and bool(pp),
            "raw_decision": _norm_decision(pp.get("decision")),
            "raw_intent": "",
            "raw_columns": [
                v for val in (pp.get("parameters") or {}).values()
                for v in (val if isinstance(val, list) else [val])
                if isinstance(v, str)
            ] if isinstance(pp.get("parameters"), dict) else [],
            "raw_method": pp.get("blueprint_id"),
            "raw_parameters": pp.get("parameters") if isinstance(pp.get("parameters"), dict) else {},
            "total_tokens": rec.get("total_tokens", 0),
            "inference_latency_ms": rec.get("inference_latency_ms", 0.0),
            "total_workflow_latency_ms": rec.get("total_workflow_latency_ms", 0.0),
        }

    analyses = rec.get("analyses", [])
    merged_outputs: dict[str, Any] = {}
    for a in analyses:
        if a.get("status") != "failed":
            for k, v in (a.get("outputs") or {}).items():
                if not isinstance(v, (dict, list)):
                    merged_outputs[k] = v
                elif k == "normality_test" and isinstance(v, dict) and "p_value" in v:
                    merged_outputs["shapiro_p_value"] = v["p_value"]

    exp = rec.get("final_explanation") or {}
    exp_text = f"{exp.get('summary', '')} " + " ".join(str(x) for x in exp.get("key_findings", []))
    raw_params = rec.get("proposed_parameters") or {}
    raw_cols = list(rec.get("proposed_columns") or [])
    if not raw_cols and isinstance(raw_params, dict):
        for v in raw_params.values():
            if isinstance(v, str):
                raw_cols.append(v)
            elif isinstance(v, list):
                raw_cols.extend(str(x) for x in v)

    # For Mode A (SLM not invoked), raw planning equals final deterministic plan
    slm_invoked = bool(rec.get("slm_invoked"))
    exec_bps = rec.get("executed_blueprints", [])
    exec_params = rec.get("executed_parameters", [])

    return {
        "case_id": rec["case_id"],
        "dataset_id": rec["dataset_id"],
        "configuration": "integrated_engine",
        "track": "track1",
        "fits_4k_context": rec.get("fits_4k_context", False),
        "json_valid": True,
        "raw_decision": _norm_decision(rec.get("plan_decision")) if not slm_invoked else ("execute" if rec.get("proposed_blueprint") else _norm_decision(rec.get("plan_decision"))),
        "raw_intent": rec.get("parsed_model_intent") or "",
        "raw_columns": raw_cols,
        "raw_method": rec.get("proposed_blueprint") if slm_invoked else (exec_bps[0] if exec_bps else None),
        "raw_parameters": raw_params if slm_invoked else (exec_params[0] if exec_params else {}),
        "final_decision": _norm_decision(rec.get("plan_decision")),
        "final_methods": exec_bps,
        "final_parameters": exec_params[0] if exec_params else {},
        "numerical_findings": merged_outputs,
        "explanation": exp_text.strip(),
        "assumptions": exp.get("limitations", []),
        "limitations": exp.get("limitations", []),
        "visualizations": rec.get("visualizations", []),
        "quality_summary": rec.get("quality_summary", {}),
        "slm_invoked": slm_invoked,
        "fallback_triggered": bool(rec.get("fallback_triggered")),
        "fallback_changed_plan": bool(rec.get("fallback_changed_plan")),
        "execution_failed": any(s == "failed" for s in rec.get("execution_statuses", [])),
        "total_tokens": rec.get("total_tokens", 0),
        "inference_latency_ms": rec.get("inference_latency_ms", 0.0),
        "total_workflow_latency_ms": rec.get("total_workflow_latency_ms", 0.0),
    }


def normalize_deterministic_record(rec: dict[str, Any]) -> dict[str, Any]:
    analyses = rec.get("analyses", [])
    merged_outputs: dict[str, Any] = {}
    for a in analyses:
        if a.get("status") != "failed":
            for k, v in (a.get("outputs") or {}).items():
                if not isinstance(v, (dict, list)):
                    merged_outputs[k] = v
                elif k == "normality_test" and isinstance(v, dict) and "p_value" in v:
                    merged_outputs["shapiro_p_value"] = v["p_value"]
    exp = rec.get("final_explanation") or {}
    exp_text = f"{exp.get('summary', '')} " + " ".join(str(x) for x in exp.get("key_findings", []))
    return {
        "case_id": rec["case_id"],
        "dataset_id": rec["dataset_id"],
        "configuration": "deterministic_control",
        "track": "track1",
        "final_decision": _norm_decision(rec.get("plan_decision")),
        "final_methods": rec.get("executed_blueprints", []),
        "numerical_findings": merged_outputs,
        "explanation": exp_text.strip(),
        "limitations": exp.get("limitations", []),
        "execution_failed": any(s == "failed" for s in rec.get("execution_statuses", [])),
        "total_tokens": 0,
        "inference_latency_ms": 0.0,
        "total_workflow_latency_ms": rec.get("total_workflow_latency_ms", 0.0),
    }
