"""Question Interpretation with SLM + Deterministic Column/Intent Matching."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ai_csv_data_analyst.core.execution_context import ExecutionContext
from ai_csv_data_analyst.intelligence.llm_client import LLMClient
from ai_csv_data_analyst.intelligence.prompt_manager import QUESTION_INTERPRETATION_SYSTEM
from ai_csv_data_analyst.intelligence.structured_output_parser import parse_json_object
from ai_csv_data_analyst.profiling.profiling_schemas import (
    CompactDatasetProfile,
    ExtendedSemanticType,
)

SUPPORTED_INTENTS = frozenset({
    "dataset_understanding",
    "descriptive_statistics",
    "data_quality",
    "frequency_analysis",
    "distribution_analysis",
    "outlier_detection",
    "correlation",
    "categorical_association",
    "group_comparison",
    "hypothesis_testing",
    "probability",
    "regression",
    "time_series_analysis",
    "visualization",
    "ambiguous",
    "unsupported",
})

_INTENT_ALIASES = {
    "summary": "descriptive_statistics",
    "descriptive": "descriptive_statistics",
    "describe": "dataset_understanding",
    "overview": "dataset_understanding",
    "quality": "data_quality",
    "outliers": "outlier_detection",
    "outlier": "outlier_detection",
    "distribution": "distribution_analysis",
    "frequency": "frequency_analysis",
    "associations": "categorical_association",
    "crosstab": "categorical_association",
    "time_series": "time_series_analysis",
    "trend": "time_series_analysis",
}

_AMBIGUOUS_PATTERNS = (
    re.compile(r"^\s*(what\s+is\s+interesting(\s+here)?|tell\s+me\s+something|analyze\s+this|insights?|anything\s+interesting)\s*[?.!]*\s*$", re.I),
    re.compile(r"^\s*(help|what\s+can\s+you\s+do|show\s+me\s+something)\s*[?.!]*\s*$", re.I),
)

_UNSUPPORTED_DOMAIN_HINTS = (
    "weather", "forecast tomorrow", "stock price", "favorite color", "blood type",
    "horoscope", "password", "credit score", "social security", "ssn", "dna",
)


@dataclass
class QuestionInterpretation:
    question: str
    objective: str
    intent: str
    target_columns: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None
    source: str = "deterministic"


def normalize_intent(raw_intent: str) -> str:
    norm = raw_intent.lower().strip().replace("-", "_").replace(" ", "_")
    norm = _INTENT_ALIASES.get(norm, norm)
    return norm if norm in SUPPORTED_INTENTS else "descriptive_statistics"


def _match_columns_in_question(question: str, columns: list[str]) -> list[str]:
    q_low = question.lower()
    matched: list[str] = []
    # Match longer column names first to avoid partial shadowing
    for col in sorted(columns, key=len, reverse=True):
        c_low = col.lower()
        c_words = c_low.replace("_", " ")
        if re.search(rf"\b{re.escape(c_low)}\b", q_low) or re.search(rf"\b{re.escape(c_words)}\b", q_low):
            if col not in matched:
                matched.append(col)
    # Preserve order of appearance in question
    matched.sort(key=lambda c: q_low.find(c.lower()) if c.lower() in q_low else q_low.find(c.lower().replace("_", " ")))
    return matched


def _column_role_groups(compact: CompactDatasetProfile) -> tuple[list[str], list[str], list[str]]:
    num_types = {ExtendedSemanticType.NUMERIC_MEASUREMENT.value, ExtendedSemanticType.ORDINAL.value}
    cat_types = {
        ExtendedSemanticType.CATEGORICAL.value,
        ExtendedSemanticType.BINARY.value,
        ExtendedSemanticType.BOOLEAN.value,
    }
    num_cols = [k for k, v in compact.columns.items() if v.extended_type in num_types]
    cat_cols = [k for k, v in compact.columns.items() if v.extended_type in cat_types]
    dt_cols = list(compact.datetime_candidates)
    return num_cols, cat_cols, dt_cols


def _build_clarification_question(compact: CompactDatasetProfile) -> str:
    num_cols, cat_cols, dt_cols = _column_role_groups(compact)
    parts: list[str] = []
    if num_cols:
        parts.append(f"numeric measures ({', '.join(num_cols[:4])})")
    if cat_cols:
        parts.append(f"categories ({', '.join(cat_cols[:4])})")
    if dt_cols:
        parts.append(f"dates ({', '.join(dt_cols[:2])})")
    cols_hint = "; ".join(parts) if parts else "the available columns"
    return (
        f"Your question is open-ended. Which specific column(s) or goal would you like to focus on? "
        f"Available fields include {cols_hint} (e.g., summarize a metric, compare across categories, "
        f"check correlations, or detect outliers)."
    )


def _infer_intent_deterministic(
    question: str,
    target_columns: list[str],
    compact: CompactDatasetProfile,
) -> tuple[str, bool, str | None]:
    q = question.lower().strip()
    num_cols, cat_cols, dt_cols = _column_role_groups(compact)
    target_nums = [c for c in target_columns if c in num_cols]
    target_cats = [c for c in target_columns if c in cat_cols]

    # 1. Explicit ambiguous queries
    if any(pat.match(q) for pat in _AMBIGUOUS_PATTERNS) or (len(q.split()) <= 3 and not target_columns and not any(
        w in q for w in ("explain", "describe", "overview", "summary", "quality", "outlier", "outliers", "missing", "duplicate")
    )):
        return "ambiguous", True, _build_clarification_question(compact)

    # 2. Explicit unsupported queries (domain concepts absent from dataset and no matched columns)
    if not target_columns and any(h in q for h in _UNSUPPORTED_DOMAIN_HINTS):
        return "unsupported", False, None

    # 3. Dataset understanding
    if any(p in q for p in ("explain my dataset", "explain the dataset", "dataset overview", "describe my dataset", "describe the dataset", "what is in this dataset")):
        return "dataset_understanding", False, None

    # 4. Data quality
    if any(w in q for w in ("quality", "missing", "duplicate", "dirty", "clean", "invalid", "completeness", "null", "problem", "inconsistent", "issue")):
        return "data_quality", False, None

    # 5. Outlier detection
    if any(w in q for w in ("outlier", "anomal", "unusual", "extreme", "spike")):
        return "outlier_detection", False, None

    # 6. Time-series analysis
    if any(w in q for w in ("trend", "over time", "time series", "timeseries", "monthly", "daily", "yearly", "over period", "chronolog")) or (
        any(dt in target_columns for dt in dt_cols) and any(w in q for w in ("over ", "change", "growth", "trajectory"))
    ):
        return "time_series_analysis", False, None

    # 7. Regression
    if any(w in q for w in ("predict", "regression", "linear model", "logistic", "explain variance")):
        return "regression", False, None

    # 8. Hypothesis testing (specific tests)
    if any(w in q for w in ("t-test", "t test", "one sample", "paired", "before and after", "benchmark", "chi-square", "chi square", "anova")):
        return "hypothesis_testing", False, None

    # 9. Probability
    if any(w in q for w in ("probab", "chance", "likely", "likelihood", "given that", "conditional")):
        return "probability", False, None

    # 10. Visualization
    if any(w in q for w in ("plot", "chart", "graph", "visualiz", "histogram", "scatter")):
        if "distribut" not in q and "normal" not in q and "skew" not in q:
            return "visualization", False, None

    # 11. Categorical association vs Correlation vs Group Comparison (role-aware!)
    if len(target_cats) >= 2 and not target_nums and any(w in q for w in ("associat", "relat", "independ", "crosstab", "depend", "correlat", "between")):
        return "categorical_association", False, None

    if len(target_nums) >= 2 and not target_cats and any(w in q for w in ("compare", "correlat", "relat", "associat", "affect", "impact", "between", "vs", "versus")):
        return "correlation", False, None

    if any(w in q for w in ("compare", "differ", "across", "by ", "between groups", "group")) and (target_cats or cat_cols) and (target_nums or num_cols):
        return "group_comparison", False, None

    if any(w in q for w in ("correlat", "relat", "associat", "affect", "impact", "drivers", "factors", "why")):
        if len(target_cats) >= 2 and not target_nums:
            return "categorical_association", False, None
        return "correlation", False, None

    # 12. Distribution analysis
    if any(w in q for w in ("distribut", "normal", "skew", "histogram", "shape", "bell curve")):
        return "distribution_analysis", False, None

    # 13. Frequency analysis
    if any(w in q for w in ("frequency", "count", "how many", "most common", "breakdown", "proportion", "categories")):
        return "frequency_analysis", False, None
    if target_cats and not target_nums:
        return "frequency_analysis", False, None

    # 14. Descriptive statistics
    if any(w in q for w in ("mean", "average", "median", "summary", "describe", "std", "min", "max")) or target_nums:
        return "descriptive_statistics", False, None

    # 15. Fallback: if question references unknown entities with no column match and no general analytical verb
    if not target_columns and not any(w in q for w in ("data", "dataset", "column", "variable", "row", "summary", "average")):
        return "unsupported", False, None

    return "dataset_understanding", False, None


def interpret_question(
    question: str,
    compact_profile: CompactDatasetProfile,
    llm_client: LLMClient | None = None,
    context: ExecutionContext | None = None,
    use_llm: bool = True,
) -> QuestionInterpretation:
    """Interpret natural-language analytical question using SLM with deterministic fallback."""
    cols = list(compact_profile.columns.keys())
    det_cols = _match_columns_in_question(question, cols)
    det_intent, det_needs_clar, det_clar_q = _infer_intent_deterministic(question, det_cols, compact_profile)

    if use_llm and llm_client is not None:
        user_prompt = json.dumps(
            {
                "question": question,
                "columns": {k: v.extended_type for k, v in compact_profile.columns.items()},
            },
            separators=(",", ":"),
        )
        try:
            resp = llm_client.chat_json(QUESTION_INTERPRETATION_SYSTEM, user_prompt)
            if context:
                context.record_llm_usage(resp.prompt_tokens, resp.completion_tokens, resp.latency_ms)
            parsed = parse_json_object(resp.content)
            llm_cols = [c for c in parsed.get("target_columns", []) if c in compact_profile.columns]
            raw_intent = str(parsed.get("intent", det_intent))
            norm_intent = normalize_intent(raw_intent)
            needs_clar = bool(parsed.get("needs_clarification", False))
            clar_q = parsed.get("clarification_question")

            # Guard against 0.8B SLM downgrading high-precision deterministic intents or hallucinating columns on ambiguous/unsupported queries
            high_precision_intents = {
                "unsupported",
                "ambiguous",
                "data_quality",
                "outlier_detection",
                "time_series_analysis",
                "categorical_association",
                "regression",
                "hypothesis_testing",
                "probability",
                "dataset_understanding",
            }
            if det_intent == "unsupported":
                norm_intent = "unsupported"
                needs_clar = False
            elif det_intent == "ambiguous":
                norm_intent = "ambiguous"
                needs_clar = True
                clar_q = det_clar_q or (str(clar_q) if clar_q else None)
            elif det_intent in high_precision_intents or (det_intent == "correlation" and len(det_cols) >= 2):
                norm_intent = det_intent

            return QuestionInterpretation(
                question=question,
                objective=str(parsed.get("objective", question)),
                intent=norm_intent,
                target_columns=det_cols or llm_cols,
                needs_clarification=needs_clar,
                clarification_question=str(clar_q) if clar_q else det_clar_q,
                source="slm",
            )
        except Exception as e:
            if context:
                context.record_event("intelligence", f"SLM question interpretation fallback: {e}")

    return QuestionInterpretation(
        question=question,
        objective=question,
        intent=det_intent,
        target_columns=det_cols,
        needs_clarification=det_needs_clar,
        clarification_question=det_clar_q,
        source="deterministic",
    )
