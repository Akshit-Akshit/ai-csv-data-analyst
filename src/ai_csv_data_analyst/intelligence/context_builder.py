"""
Progressive Context Builder for Token-Efficient Local SLM Prompts.

Never sends raw CSV datasets to the LLM. Expands context across 5 levels
and measures approximate token consumption.
"""

from __future__ import annotations

import json
from typing import Any

from ai_csv_data_analyst.core.schemas import AnalysisResult
from ai_csv_data_analyst.profiling.profiling_schemas import CompactDatasetProfile


def estimate_tokens(text: str) -> int:
    """Deterministic character-based token estimate (~4 chars/token for English/JSON)."""
    return max(1, (len(text) + 3) // 4)


class ContextBuilder:
    """Builds compact, progressive-level JSON contexts within a token budget."""

    def __init__(self, token_budget: int = 2048) -> None:
        self.token_budget = token_budget

    def build_level_1_overview(self, compact: CompactDatasetProfile) -> str:
        """Level 1: Dataset dimensions and column names/semantic types only."""
        return json.dumps(compact.to_overview_dict(), separators=(",", ":"))

    def build_level_2_relevant_columns(
        self,
        compact: CompactDatasetProfile,
        target_columns: list[str],
    ) -> str:
        """Level 2: Overview + summaries for only the relevant columns."""
        payload = compact.to_relevant_columns_dict(target_columns)
        return json.dumps(payload, separators=(",", ":"))

    def build_level_3_results(
        self,
        compact: CompactDatasetProfile,
        results: list[AnalysisResult],
    ) -> str:
        """Level 3: Compact statistical results & validation status for interpretation."""
        payload = {
            "dataset": {"rows": compact.row_count, "columns": compact.column_count},
            "results": [
                {
                    "procedure": r.procedure_name,
                    "status": r.status.value,
                    "n": r.sample_size,
                    "outputs": r.outputs,
                    "warnings": r.warnings,
                    "validation": r.validation.to_dict(),
                }
                for r in results
            ],
        }
        text = json.dumps(payload, separators=(",", ":"), default=str)
        if estimate_tokens(text) > self.token_budget:
            # Trim verbose arrays (e.g. histogram bins) if over budget
            for item in payload["results"]:
                outs = item.get("outputs", {})
                if isinstance(outs, dict) and "histogram" in outs:
                    outs["histogram"] = "<omitted_for_token_budget>"
            text = json.dumps(payload, separators=(",", ":"), default=str)
        return text
