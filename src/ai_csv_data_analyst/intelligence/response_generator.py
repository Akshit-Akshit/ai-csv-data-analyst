"""Result Interpretation and Accessible Natural-Language Response Generation."""

from __future__ import annotations

from typing import Any

from ai_csv_data_analyst.core.execution_context import ExecutionContext
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus, ValidationStatus
from ai_csv_data_analyst.intelligence.context_builder import ContextBuilder
from ai_csv_data_analyst.intelligence.llm_client import LLMClient
from ai_csv_data_analyst.intelligence.prompt_manager import RESPONSE_INTERPRETATION_SYSTEM
from ai_csv_data_analyst.intelligence.structured_output_parser import parse_json_object
from ai_csv_data_analyst.profiling.profiling_schemas import CompactDatasetProfile
from ai_csv_data_analyst.quality.quality_schemas import QualityReport


def _deterministic_explanation(
    question: str,
    results: list[AnalysisResult],
    clarification_message: str | None = None,
    abstention_reason: str | None = None,
    quality_report: QualityReport | None = None,
) -> dict[str, Any]:
    if clarification_message:
        return {
            "summary": clarification_message,
            "key_findings": [],
            "limitations": ["Awaiting user clarification before executing statistical procedures."],
            "next_steps": ["Specify the target column(s) or analytical goal."],
            "needs_clarification": True,
            "source": "deterministic",
        }

    if abstention_reason and not results:
        return {
            "summary": abstention_reason,
            "key_findings": [],
            "limitations": [abstention_reason],
            "next_steps": ["Rephrase the question using columns and metrics present in the dataset."],
            "abstained": True,
            "source": "deterministic",
        }

    findings: list[str] = []
    limitations: list[str] = []

    if quality_report is not None and any(
        w in question.lower() for w in ("quality", "missing", "duplicate", "dirty", "clean", "invalid", "inconsistent", "problem", "issue")
    ):
        findings.append(
            f"Overall data quality score: {quality_report.overall_score}/100 "
            f"(data_errors={len(quality_report.errors)}, data_warnings={len(quality_report.warnings)}, "
            f"suspicious_observations={len(quality_report.suspicious_observations)}, "
            f"statistical_anomalies={len(quality_report.statistical_anomalies)})."
        )
        for issue in quality_report.errors[:4]:
            findings.append(f"[Data Error - integrity] {issue.explanation}")
        for issue in quality_report.warnings[:4]:
            findings.append(f"[Data Warning] {issue.explanation}")
        for issue in quality_report.suspicious_observations[:3]:
            findings.append(f"[Suspicious Observation] {issue.explanation}")
        for issue in quality_report.statistical_anomalies[:3]:
            findings.append(f"[Statistical Anomaly - investigate, not automatic error] {issue.explanation}")

    for r in results:
        if r.status == ExecutionStatus.FAILED or r.validation.status == ValidationStatus.INVALID:
            err_msg = "; ".join(r.errors or r.validation.errors) or "Validation failed."
            limitations.append(f"{r.procedure_name} could not produce a valid result: {err_msg}")
            continue
        findings.append(
            f"{r.procedure_name} (n={r.sample_size}): "
            + ", ".join(f"{k}={v}" for k, v in list(r.outputs.items())[:6] if not isinstance(v, (dict, list)))
        )
        limitations.extend(r.warnings)

    if not findings:
        summary = f"Unable to complete analysis for '{question}' due to data or prerequisite constraints."
    else:
        summary = f"Completed {len(findings)} validated analytical finding(s) for '{question}'."

    return {
        "summary": summary,
        "key_findings": findings,
        "limitations": limitations or ["Results reflect observed sample only; correlation does not imply causation."],
        "next_steps": ["Review data-quality warnings and inspect subgroup distributions if needed."],
        "source": "deterministic",
    }


def generate_response(
    question: str,
    compact_profile: CompactDatasetProfile,
    results: list[AnalysisResult],
    llm_client: LLMClient | None = None,
    context: ExecutionContext | None = None,
    use_llm: bool = True,
    clarification_message: str | None = None,
    abstention_reason: str | None = None,
    quality_report: QualityReport | None = None,
) -> dict[str, Any]:
    """Generate a clear, honest explanation grounded strictly in validated results."""
    if clarification_message or (abstention_reason and not results):
        return _deterministic_explanation(
            question,
            results,
            clarification_message=clarification_message,
            abstention_reason=abstention_reason,
            quality_report=quality_report,
        )

    valid_results = [
        r for r in results
        if r.status != ExecutionStatus.FAILED and r.validation.status != ValidationStatus.INVALID
    ]

    if use_llm and llm_client is not None and valid_results:
        ctx_builder = ContextBuilder()
        compact_results = ctx_builder.build_level_3_results(compact_profile, valid_results)
        user_prompt = f"Question: {question}\nValidatedResults: {compact_results}"
        try:
            resp = llm_client.chat_json(RESPONSE_INTERPRETATION_SYSTEM, user_prompt)
            if context:
                context.record_llm_usage(resp.prompt_tokens, resp.completion_tokens, resp.latency_ms)
            parsed = parse_json_object(resp.content)
            return {
                "summary": str(parsed.get("summary", "")),
                "key_findings": list(parsed.get("key_findings", [])),
                "limitations": list(parsed.get("limitations", [])),
                "next_steps": list(parsed.get("next_steps", [])),
                "source": "slm",
            }
        except Exception as e:
            if context:
                context.record_event("response", f"SLM response fallback to deterministic: {e}")

    return _deterministic_explanation(question, results, quality_report=quality_report)
