"""Analytical Planner & Whitelisted Blueprint Selector."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ai_csv_data_analyst.blueprints.blueprint_matcher import match_blueprints
from ai_csv_data_analyst.blueprints.blueprint_registry import BlueprintRegistry
from ai_csv_data_analyst.core.execution_context import ExecutionContext
from ai_csv_data_analyst.intelligence.llm_client import LLMClient
from ai_csv_data_analyst.intelligence.prompt_manager import BLUEPRINT_SELECTION_SYSTEM
from ai_csv_data_analyst.intelligence.question_interpreter import (
    QuestionInterpretation,
    _build_clarification_question,
    normalize_intent,
)
from ai_csv_data_analyst.intelligence.structured_output_parser import (
    parse_json_object,
    validate_plan_against_whitelist,
)
from ai_csv_data_analyst.profiling.profiling_schemas import (
    CompactDatasetProfile,
    ExtendedSemanticType,
)


@dataclass
class PlannedStep:
    blueprint_id: str
    parameters: dict[str, Any]
    rationale: str = ""


@dataclass
class AnalyticalPlan:
    decision: str  # recommend_analysis | request_information | abstain
    steps: list[PlannedStep] = field(default_factory=list)
    rationale: str = ""
    confidence: float = 0.0
    clarification_message: str | None = None
    source: str = "deterministic"


def _numeric_cols(compact: CompactDatasetProfile) -> list[str]:
    return [
        k for k, v in compact.columns.items()
        if v.extended_type in (ExtendedSemanticType.NUMERIC_MEASUREMENT.value, ExtendedSemanticType.ORDINAL.value)
        and not v.is_constant
    ]


def _categorical_cols(compact: CompactDatasetProfile) -> list[str]:
    return [
        k for k, v in compact.columns.items()
        if v.extended_type in (
            ExtendedSemanticType.CATEGORICAL.value,
            ExtendedSemanticType.BINARY.value,
            ExtendedSemanticType.BOOLEAN.value,
        )
        and not v.is_constant
    ]


def _binary_cols(compact: CompactDatasetProfile) -> list[str]:
    return [
        k for k, v in compact.columns.items()
        if v.extended_type in (ExtendedSemanticType.BINARY.value, ExtendedSemanticType.BOOLEAN.value)
        and not v.is_constant
    ]


def _deterministic_plan(
    interp: QuestionInterpretation,
    compact: CompactDatasetProfile,
    registry: BlueprintRegistry,
) -> AnalyticalPlan:
    num_cols = _numeric_cols(compact)
    cat_cols = _categorical_cols(compact)
    bin_cols = _binary_cols(compact)
    dt_cols = list(compact.datetime_candidates)
    targets = interp.target_columns

    target_nums = [c for c in targets if c in num_cols]
    target_cats = [c for c in targets if c in cat_cols]
    target_dts = [c for c in targets if c in dt_cols]

    intent = normalize_intent(interp.intent)

    if intent == "unsupported":
        return AnalyticalPlan(
            decision="abstain",
            rationale=(
                f"Cannot answer '{interp.question}' from this dataset: the requested concepts or columns "
                f"are not present in the dataset schema ({list(compact.columns.keys())[:8]})."
            ),
            confidence=0.92,
        )

    if intent == "ambiguous" or interp.needs_clarification:
        clar = interp.clarification_question or _build_clarification_question(compact)
        return AnalyticalPlan(
            decision="request_information",
            rationale="Question is ambiguous and requires user clarification on target columns or objective.",
            clarification_message=clar,
            confidence=0.85,
        )

    if intent == "data_quality":
        steps: list[PlannedStep] = []
        if target_nums or num_cols:
            col = (target_nums or num_cols)[0]
            steps.append(PlannedStep("outlier_detection", {"column": col, "method": "iqr"}, "Inspect statistical outliers alongside quality diagnostics."))
        return AnalyticalPlan(
            decision="recommend_analysis",
            steps=steps,
            rationale="Surfaced deterministic data-quality diagnostics (missingness, duplicates, invalid tokens, and outliers).",
            confidence=0.9,
        )

    if intent == "dataset_understanding":
        steps = []
        if num_cols:
            steps.append(PlannedStep("descriptive_stats_numeric", {"column": num_cols[0]}, f"Summarize primary numeric measure '{num_cols[0]}'."))
        if cat_cols:
            steps.append(PlannedStep("categorical_frequency", {"column": cat_cols[0]}, f"Summarize primary category '{cat_cols[0]}'."))
        if steps:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=steps,
                rationale="Providing dataset overview via primary numeric descriptive statistics and categorical frequencies.",
                confidence=0.85,
            )

    if intent == "time_series_analysis":
        if not dt_cols:
            return AnalyticalPlan(
                decision="abstain",
                rationale="Time-series trend analysis is not possible because no valid datetime column was detected in the dataset.",
                confidence=0.9,
            )
        if not (target_nums or num_cols):
            return AnalyticalPlan(
                decision="abstain",
                rationale="Time-series trend analysis requires a numeric measurement column alongside a datetime column.",
                confidence=0.9,
            )
        d_col = (target_dts or dt_cols)[0]
        if d_col in compact.ambiguous_datetime_candidates:
            info = compact.ambiguous_datetime_candidates[d_col]
            sample = info["sample_values"][0] if info.get("sample_values") else "01/02/2015"
            fmts = info.get("candidate_formats", ["DD/MM/YYYY", "MM/DD/YYYY"])
            return AnalyticalPlan(
                decision="request_information",
                rationale=f"Column '{d_col}' has {info.get('unresolved_count', 'multiple')} dates with unresolved format ambiguity.",
                clarification_message=(
                    f"Column '{d_col}' contains dates such as '{sample}'. "
                    f"Should I interpret these as {fmts[0]} or {fmts[1]}?"
                ),
                confidence=0.95,
            )
        if registry.has("time_series_trend"):
            v_col = (target_nums or num_cols)[0]
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("time_series_trend", {"date_col": d_col, "value_col": v_col}, f"Analyze temporal trend of '{v_col}' over '{d_col}'.")],
                rationale=f"Selected time-series trend analysis for '{v_col}' over '{d_col}'.",
                confidence=0.9,
            )

    if intent == "outlier_detection" and (target_nums or num_cols):
        col = (target_nums or num_cols)[0]
        return AnalyticalPlan(
            decision="recommend_analysis",
            steps=[PlannedStep("outlier_detection", {"column": col, "method": "iqr"}, "Detect statistical outliers using IQR.")],
            rationale=f"Selected IQR outlier detection for numeric column '{col}'.",
            confidence=0.88,
        )

    if intent == "distribution_analysis" and (target_nums or num_cols):
        col = (target_nums or num_cols)[0]
        return AnalyticalPlan(
            decision="recommend_analysis",
            steps=[PlannedStep("distribution_analysis", {"column": col}, "Assess shape, normality, and suitable distribution fits.")],
            rationale=f"Selected distribution analysis for '{col}'.",
            confidence=0.88,
        )

    if intent == "frequency_analysis" and (target_cats or cat_cols):
        col = (target_cats or cat_cols)[0]
        return AnalyticalPlan(
            decision="recommend_analysis",
            steps=[PlannedStep("categorical_frequency", {"column": col}, "Compute category counts and proportions.")],
            rationale=f"Selected categorical frequency analysis for '{col}'.",
            confidence=0.88,
        )

    if intent == "categorical_association":
        cats = target_cats if len(target_cats) >= 2 else cat_cols
        if len(cats) >= 2:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("chi_square_independence", {"col_x": cats[0], "col_y": cats[1]}, "Test categorical independence via Chi-square.")],
                rationale=f"Testing categorical association between '{cats[0]}' and '{cats[1]}'.",
                confidence=0.88,
            )

    if intent == "group_comparison":
        if len(target_nums) >= 2 and not target_cats:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("bivariate_correlation", {"col_x": target_nums[0], "col_y": target_nums[1]}, "Compare two numeric variables via correlation.")],
                rationale=f"Comparing two numeric variables '{target_nums[0]}' and '{target_nums[1]}'.",
                confidence=0.85,
            )
        v_col = (target_nums or num_cols)[0] if (target_nums or num_cols) else None
        g_col = (target_cats or cat_cols)[0] if (target_cats or cat_cols) else None
        if v_col and g_col:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("group_comparison", {"value_col": v_col, "group_col": g_col}, "Compare numeric measure across groups.")],
                rationale=f"Comparing '{v_col}' across '{g_col}' groups.",
                confidence=0.88,
            )

    if intent == "correlation":
        if len(target_cats) >= 2 and not target_nums:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("chi_square_independence", {"col_x": target_cats[0], "col_y": target_cats[1]}, "Test categorical association.")],
                rationale=f"Testing categorical association between '{target_cats[0]}' and '{target_cats[1]}'.",
                confidence=0.88,
            )
        if len(target_nums) >= 2:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("bivariate_correlation", {"col_x": target_nums[0], "col_y": target_nums[1]}, "Measure bivariate association.")],
                rationale=f"Computing correlation between '{target_nums[0]}' and '{target_nums[1]}'.",
                confidence=0.88,
            )
        if len(target_nums) == 1 and len(num_cols) >= 2:
            focus = target_nums[0]
            others = [c for c in num_cols if c != focus][:7]
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("correlation_matrix", {"columns": [focus] + others}, f"Find numeric factors correlated with '{focus}'.")],
                rationale=f"Computing correlation matrix centered on '{focus}'.",
                confidence=0.85,
            )
        if len(num_cols) >= 2:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("correlation_matrix", {"columns": num_cols[:8]}, "Explore correlations across numeric measurements.")],
                rationale="Computing correlation matrix across numeric measurements.",
                confidence=0.82,
            )
        if len(cat_cols) >= 2:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("chi_square_independence", {"col_x": cat_cols[0], "col_y": cat_cols[1]}, "Test categorical association.")],
                rationale=f"Testing categorical association between '{cat_cols[0]}' and '{cat_cols[1]}'.",
                confidence=0.8,
            )

    if intent == "regression":
        if target_cats and target_cats[0] in bin_cols and num_cols:
            t_col = target_cats[0]
            preds = [c for c in (target_nums or num_cols) if c != t_col][:5]
            if preds:
                return AnalyticalPlan(
                    decision="recommend_analysis",
                    steps=[PlannedStep("logistic_regression", {"target_col": t_col, "predictor_cols": preds}, "Fit binary logistic regression.")],
                    rationale=f"Modeling binary outcome '{t_col}' using predictors {preds}.",
                    confidence=0.84,
                )
        if len(num_cols) >= 2:
            t_col = target_nums[0] if target_nums else num_cols[-1]
            preds = [c for c in num_cols if c != t_col][:5]
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("linear_regression", {"target_col": t_col, "predictor_cols": preds}, "Fit OLS linear regression.")],
                rationale=f"Modeling '{t_col}' using numeric predictors {preds}.",
                confidence=0.84,
            )

    if intent == "hypothesis_testing":
        q_low = interp.question.lower()
        if "paired" in q_low or "before and after" in q_low:
            if len(target_nums) >= 2:
                return AnalyticalPlan(
                    decision="recommend_analysis",
                    steps=[PlannedStep("paired_t_test", {"col_before": target_nums[0], "col_after": target_nums[1]}, "Run paired t-test.")],
                    rationale=f"Comparing paired columns '{target_nums[0]}' and '{target_nums[1]}'.",
                    confidence=0.85,
                )
        if "chi" in q_low and len(target_cats or cat_cols) >= 2:
            cats = target_cats if len(target_cats) >= 2 else cat_cols
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("chi_square_independence", {"col_x": cats[0], "col_y": cats[1]}, "Run Chi-square independence test.")],
                rationale=f"Testing independence between '{cats[0]}' and '{cats[1]}'.",
                confidence=0.85,
            )
        if ("one sample" in q_low or "benchmark" in q_low) and (target_nums or num_cols):
            m = re.search(r"(-?\d+(?:\.\d+)?)", interp.question)
            if m:
                col = (target_nums or num_cols)[0]
                return AnalyticalPlan(
                    decision="recommend_analysis",
                    steps=[PlannedStep("one_sample_t_test", {"column": col, "popmean": float(m.group(1))}, "Run one-sample t-test.")],
                    rationale=f"Testing mean of '{col}' against benchmark {m.group(1)}.",
                    confidence=0.85,
                )
        if (target_nums or num_cols) and (target_cats or cat_cols):
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("group_comparison", {"value_col": (target_nums or num_cols)[0], "group_col": (target_cats or cat_cols)[0]}, "Compare groups.")],
                rationale="Comparing group means via hypothesis test.",
                confidence=0.8,
            )

    if intent == "probability":
        return AnalyticalPlan(
            decision="request_information",
            rationale="Probability estimation requires an explicit column, comparison operator, and target value.",
            clarification_message="Please specify the exact event or threshold you want the probability for (e.g., 'probability that Region == North' or 'probability that Sales_Amount > 5000').",
            confidence=0.8,
        )

    if intent == "visualization":
        if target_dts and (target_nums or num_cols) and registry.has("time_series_trend"):
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("time_series_trend", {"date_col": target_dts[0], "value_col": (target_nums or num_cols)[0]}, "Analyze trend for line visualization.")],
                rationale="Preparing trend analysis and visualization.",
                confidence=0.82,
            )
        if len(target_nums) >= 2:
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("bivariate_correlation", {"col_x": target_nums[0], "col_y": target_nums[1]}, "Analyze relationship for scatter visualization.")],
                rationale="Preparing bivariate analysis and scatter plot.",
                confidence=0.82,
            )
        if target_nums or num_cols:
            col = (target_nums or num_cols)[0]
            return AnalyticalPlan(
                decision="recommend_analysis",
                steps=[PlannedStep("distribution_analysis", {"column": col}, "Analyze distribution for histogram visualization.")],
                rationale=f"Preparing distribution analysis and histogram for '{col}'.",
                confidence=0.82,
            )

    # Default descriptive summary
    if target_nums:
        return AnalyticalPlan(
            decision="recommend_analysis",
            steps=[PlannedStep("descriptive_stats_numeric", {"column": target_nums[0]}, "Compute descriptive statistics.")],
            rationale=f"Computing descriptive statistics for '{target_nums[0]}'.",
            confidence=0.85,
        )
    if target_cats:
        return AnalyticalPlan(
            decision="recommend_analysis",
            steps=[PlannedStep("categorical_frequency", {"column": target_cats[0]}, "Compute category frequencies.")],
            rationale=f"Computing frequency distribution for '{target_cats[0]}'.",
            confidence=0.85,
        )
    if num_cols:
        return AnalyticalPlan(
            decision="recommend_analysis",
            steps=[PlannedStep("descriptive_stats_numeric", {"column": num_cols[0]}, "Compute descriptive statistics.")],
            rationale=f"Computing descriptive statistics for primary numeric column '{num_cols[0]}'.",
            confidence=0.7,
        )
    if cat_cols:
        return AnalyticalPlan(
            decision="recommend_analysis",
            steps=[PlannedStep("categorical_frequency", {"column": cat_cols[0]}, "Compute category frequencies.")],
            rationale=f"Computing frequency distribution for '{cat_cols[0]}'.",
            confidence=0.7,
        )

    return AnalyticalPlan(
        decision="abstain",
        rationale="No suitable numeric or categorical columns found for automated analysis.",
        confidence=0.9,
    )


def should_invoke_slm(
    interp: QuestionInterpretation,
    compact: CompactDatasetProfile,
    registry: BlueprintRegistry,
) -> tuple[bool, str]:
    """
    Determine whether SLM invocation is required (Mode B) or can be bypassed
    reliably by deterministic routing (Mode A) or clarification/abstention (Mode C).
    """
    det_intent = normalize_intent(interp.intent)
    if det_intent in ("unsupported", "ambiguous", "probability") or interp.needs_clarification:
        return False, f"Mode C: deterministic {det_intent} handling"

    det_plan = _deterministic_plan(interp, compact, registry)
    if det_plan.decision != "recommend_analysis":
        return False, f"Mode C: deterministic {det_plan.decision}"

    if det_intent in ("dataset_understanding", "data_quality"):
        q_low = interp.question.lower()
        explicit_dataset_q = any(
            k in q_low
            for k in ("explain my dataset", "explain the dataset", "describe my dataset", "describe the dataset", "overview", "quality", "missing", "duplicate", "clean", "dirty", "invalid")
        )
        if explicit_dataset_q:
            return False, f"Mode A: explicit {det_intent} request"
        return True, f"Mode B: exploratory or indirect {det_intent} phrasing"

    # Check if all columns used by the deterministic plan were explicitly grounded in target_columns
    if det_plan.steps and interp.target_columns:
        step = det_plan.steps[0]
        spec = registry.get(step.blueprint_id)
        needed_cols: list[str] = []
        for col_param in spec.required_columns:
            val = step.parameters.get(col_param)
            if isinstance(val, str):
                needed_cols.append(val)
            elif isinstance(val, list):
                needed_cols.extend(val[:1])
        if needed_cols and all(c in interp.target_columns for c in needed_cols):
            return False, f"Mode A: high-confidence deterministic routing ({step.blueprint_id} on {needed_cols})"

    return True, "Mode B: SLM-assisted interpretation (unfamiliar phrasing or implicit columns)"


def plan_analysis(
    interp: QuestionInterpretation,
    compact: CompactDatasetProfile,
    registry: BlueprintRegistry,
    llm_client: LLMClient | None = None,
    context: ExecutionContext | None = None,
    use_llm: bool = True,
    allow_deterministic_fallback: bool = True,
) -> AnalyticalPlan:
    """Select and parameterize validated blueprints using SLM with deterministic validation & fallback."""
    det_intent = normalize_intent(interp.intent)

    # Never let SLM hallucinate a blueprint on clearly unsupported or ambiguous questions
    if det_intent in ("unsupported", "ambiguous"):
        return _deterministic_plan(interp, compact, registry)

    if use_llm and llm_client is not None:
        candidate_specs = match_blueprints(interp.question, registry.list_specs(), top_k=5)
        user_prompt = json.dumps(
            {
                "question": interp.question,
                "intent": det_intent,
                "target_columns": interp.target_columns,
                "dataset_overview": compact.to_overview_dict(),
                "candidate_blueprints": [s.to_compact_dict() for s in candidate_specs],
            },
            separators=(",", ":"),
        )
        try:
            resp = llm_client.chat_json(BLUEPRINT_SELECTION_SYSTEM, user_prompt)
            if context:
                context.record_llm_usage(resp.prompt_tokens, resp.completion_tokens, resp.latency_ms)
            parsed = parse_json_object(resp.content)
            valid, errs = validate_plan_against_whitelist(
                parsed,
                registry,
                set(compact.columns.keys()),
                compact_profile=compact,
            )
            if valid:
                decision = parsed.get("decision", "recommend_analysis")
                # If SLM requests info or abstains on a clear, deterministically resolvable request,
                # evaluate deterministic fallback when enabled.
                if decision in ("request_information", "abstain") and det_intent not in ("ambiguous", "unsupported", "probability"):
                    if allow_deterministic_fallback:
                        det_plan = _deterministic_plan(interp, compact, registry)
                        if det_plan.decision == "recommend_analysis":
                            if context:
                                context.record_event("planning", f"SLM returned '{decision}'; resolved via deterministic fallback.")
                            return det_plan
                # Verify SLM blueprint aligns with high-precision intents when fallback is allowed
                expected_bp_by_intent = {
                    "outlier_detection": {"outlier_detection"},
                    "time_series_analysis": {"time_series_trend"},
                    "categorical_association": {"chi_square_independence"},
                    "regression": {"linear_regression", "logistic_regression"},
                    "correlation": {"bivariate_correlation", "correlation_matrix"},
                }
                if allow_deterministic_fallback and decision == "recommend_analysis" and det_intent in expected_bp_by_intent:
                    if parsed.get("blueprint_id") not in expected_bp_by_intent[det_intent]:
                        det_plan = _deterministic_plan(interp, compact, registry)
                        if context:
                            context.record_event("planning", f"SLM blueprint '{parsed.get('blueprint_id')}' misaligned with intent '{det_intent}'; used deterministic fallback.")
                        return det_plan
                if allow_deterministic_fallback and det_intent == "data_quality" and decision == "recommend_analysis":
                    return _deterministic_plan(interp, compact, registry)
                steps = []
                if decision == "recommend_analysis" and parsed.get("blueprint_id"):
                    steps.append(
                        PlannedStep(
                            blueprint_id=parsed["blueprint_id"],
                            parameters=parsed.get("parameters", {}),
                            rationale=str(parsed.get("rationale", "")),
                        )
                    )
                return AnalyticalPlan(
                    decision=decision,
                    steps=steps,
                    rationale=str(parsed.get("rationale", "")),
                    confidence=float(parsed.get("confidence", 0.7)),
                    clarification_message=parsed.get("clarification_question"),
                    source="slm",
                )
            elif context:
                context.record_event("planning", f"Rejected SLM plan against whitelist: {errs}")
        except Exception as e:
            if context:
                context.record_event("planning", f"SLM planning fallback to deterministic: {e}")

    if not allow_deterministic_fallback and use_llm:
        return AnalyticalPlan(
            decision="abstain",
            rationale="SLM could not produce a valid analytical plan and deterministic fallback is disabled.",
            confidence=0.0,
            source="slm",
        )

    return _deterministic_plan(interp, compact, registry)
