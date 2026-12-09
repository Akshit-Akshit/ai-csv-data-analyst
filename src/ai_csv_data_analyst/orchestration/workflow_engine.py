"""
End-to-End Autonomous Analytical Workflow Engine.

Coordinates:
CSV Ingestion -> Profiling -> Data Quality -> Question Interpretation ->
Analytical Planning -> Blueprint Validation -> Deterministic Execution ->
Result Validation -> Visualization -> SLM/Deterministic Explanation -> Audit Report.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ai_csv_data_analyst.blueprints.blueprint_registry import (
    BlueprintRegistry,
    get_default_registry,
)
from ai_csv_data_analyst.core.artifact_manager import ArtifactManager
from ai_csv_data_analyst.core.config import AnalystConfig
from ai_csv_data_analyst.core.execution_context import ExecutionContext
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus, ValidationStatus
from ai_csv_data_analyst.ingestion.csv_loader import IngestionResult, ingest_csv
from ai_csv_data_analyst.intelligence.analytical_planner import plan_analysis, should_invoke_slm
from ai_csv_data_analyst.intelligence.llm_client import LLMClient
from ai_csv_data_analyst.intelligence.question_interpreter import interpret_question
from ai_csv_data_analyst.intelligence.response_generator import generate_response
from ai_csv_data_analyst.memory.dataset_cache import DatasetCache
from ai_csv_data_analyst.memory.execution_history import (
    ExecutionHistory,
    ExecutionHistoryEntry,
)
from ai_csv_data_analyst.memory.result_cache import ResultCache
from ai_csv_data_analyst.orchestration.execution_manager import execute_blueprint
from ai_csv_data_analyst.profiler import DatasetProfile, profile_csv
from ai_csv_data_analyst.profiling.dataset_profiler import build_compact_profile
from ai_csv_data_analyst.profiling.profiling_schemas import CompactDatasetProfile
from ai_csv_data_analyst.quality.quality_schemas import QualityReport
from ai_csv_data_analyst.quality.quality_scorer import assess_data_quality
from ai_csv_data_analyst.reporting.report_builder import build_analysis_report
from ai_csv_data_analyst.visualization.chart_selector import select_chart_type
from ai_csv_data_analyst.visualization.plot_generator import generate_plot


class AnalyticalSession:
    """Stateful, auditable analytical session for a CSV dataset."""

    def __init__(
        self,
        config: AnalystConfig | None = None,
        registry: BlueprintRegistry | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.config = config or AnalystConfig()
        self.registry = registry or get_default_registry()
        self.llm_client = llm_client or LLMClient(self.config.llm)
        self.dataset_cache = DatasetCache(self.config.cache.max_dataset_entries)
        self.result_cache = ResultCache(self.config.cache.max_result_entries)
        history_path = self.config.cache.history_path if self.config.cache.persist_history else None
        self.history = ExecutionHistory(persist_path=history_path)
        self.artifact_manager = ArtifactManager(self.config.execution.artifact_dir)

        self.ingestion: IngestionResult | None = None
        self.profile: DatasetProfile | None = None
        self.compact_profile: CompactDatasetProfile | None = None
        self.quality_report: QualityReport | None = None

    def load(
        self,
        file_path: str | Path,
        delimiter: str | None = ",",
        strict_mode: bool | None = None,
    ) -> "AnalyticalSession":
        """Ingest, profile, and assess data quality for a CSV file (single-read when possible)."""
        path = Path(file_path)
        sample_rows = self.config.execution.sample_rows_for_large_files
        chunk_size = None
        if path.exists() and path.is_file():
            if path.stat().st_size > self.config.execution.large_file_threshold_bytes:
                chunk_size = self.config.execution.chunk_size_rows

        ing = ingest_csv(
            file_path,
            delimiter=delimiter,
            config=self.config.profiling,
            strict_mode=strict_mode,
            sample_rows=sample_rows,
            chunk_size=chunk_size,
        )
        cache_key = DatasetCache.make_key(ing.dataset_id, self.config.profiling)
        cached = self.dataset_cache.get(cache_key) if self.config.cache.enabled else None
        if cached is not None:
            prof, compact, qual = cached
        else:
            prof = profile_csv(
                file_path,
                delimiter=delimiter,
                config=self.config.profiling,
                strict_mode=strict_mode,
                loaded_csv=ing.loaded_csv,
            )
            compact = build_compact_profile(prof, dataset_id=ing.dataset_id)
            qual = assess_data_quality(prof, df=ing.dataframe, dataset_id=ing.dataset_id)
            if self.config.cache.enabled:
                self.dataset_cache.put(cache_key, (prof, compact, qual))

        self.ingestion = ing
        self.profile = prof
        self.compact_profile = compact
        self.quality_report = qual
        return self

    def resolve_date_format(self, column: str, date_format: str) -> "AnalyticalSession":
        """
        Apply an explicit date format (e.g. '%d.%m.%Y' or '%m.%d.%Y') to a column,
        re-profile without re-reading from disk, and update quality & compact profile.
        """
        if not self.ingestion:
            raise RuntimeError("No dataset loaded. Call session.load(csv_path) first.")

        updated_formats = dict(self.config.profiling.per_column_date_formats)
        updated_formats[column] = date_format
        new_prof_cfg = replace(self.config.profiling, per_column_date_formats=updated_formats)
        self.config = replace(self.config, profiling=new_prof_cfg)

        prof = profile_csv(
            self.ingestion.file_path,
            delimiter=self.ingestion.delimiter,
            config=self.config.profiling,
            loaded_csv=self.ingestion.loaded_csv,
        )
        compact = build_compact_profile(prof, dataset_id=self.ingestion.dataset_id)
        qual = assess_data_quality(prof, df=self.ingestion.dataframe, dataset_id=self.ingestion.dataset_id)

        if self.config.cache.enabled:
            cache_key = DatasetCache.make_key(self.ingestion.dataset_id, self.config.profiling)
            self.dataset_cache.put(cache_key, (prof, compact, qual))

        self.profile = prof
        self.compact_profile = compact
        self.quality_report = qual
        return self

    def _maybe_generate_visualizations(
        self,
        results: list[AnalysisResult],
        ctx: ExecutionContext,
    ) -> list[dict[str, Any]]:
        """Generate chart artifacts for validated analytical results."""
        assert self.ingestion is not None and self.compact_profile is not None
        viz_list: list[dict[str, Any]] = []
        df = self.ingestion.dataframe
        cols = self.compact_profile.columns

        for idx, res in enumerate(results):
            if res.status == ExecutionStatus.FAILED or res.validation.status == ValidationStatus.INVALID:
                continue
            bp = res.blueprint_id or ""
            iref = res.input_references
            col_x: str | None = None
            col_y: str | None = None

            if bp in ("descriptive_stats_numeric", "distribution_analysis", "outlier_detection", "categorical_frequency", "one_sample_t_test"):
                col_x = iref.get("column")
            elif bp in ("bivariate_correlation", "paired_t_test"):
                col_x = iref.get("col_x") or iref.get("col_before")
                col_y = iref.get("col_y") or iref.get("col_after")
            elif bp == "group_comparison":
                col_x = iref.get("group_col")
                col_y = iref.get("value_col")
            elif bp == "time_series_trend":
                col_x = iref.get("date_col")
                col_y = iref.get("value_col")
            elif bp == "linear_regression":
                preds = iref.get("predictors", [])
                col_x = preds[0] if isinstance(preds, list) and preds else None
                col_y = iref.get("target")

            if not col_x or col_x not in df.columns or col_x not in cols:
                continue
            if col_y and (col_y not in df.columns or col_y not in cols):
                col_y = None

            x_type = cols[col_x].extended_type
            y_type = cols[col_y].extended_type if col_y else None
            chart_type = select_chart_type(x_type, y_type)
            out_path = self.artifact_manager.allocate_path(f"{ctx.execution_id}_{idx}_{bp}.png")
            try:
                saved = generate_plot(df, chart_type, col_x, out_path, col_y=col_y)
                viz_list.append({
                    "blueprint_id": bp,
                    "chart_type": chart_type,
                    "col_x": col_x,
                    "col_y": col_y,
                    "path": str(saved),
                })
            except Exception as e:
                ctx.record_event("visualization", f"Skipped chart for '{bp}': {e}")

        return viz_list

    def ask(
        self,
        question: str,
        use_llm: bool = True,
        routing_mode: str | None = None,
    ) -> dict[str, Any]:
        """
        Answer a natural-language analytical question using validated blueprints.

        `routing_mode`:
          - None: uses 'selective' if `use_llm` and `config.execution.selective_slm`, else 'deterministic' or 'combined'.
          - 'selective': Mode A (deterministic) / Mode B (SLM) / Mode C (clarify/abstain).
          - 'combined': always invokes SLM with deterministic fallback.
          - 'slm_only': invokes SLM without deterministic fallback.
          - 'deterministic': never invokes SLM.
        """
        if not self.ingestion or not self.profile or not self.compact_profile or not self.quality_report:
            raise RuntimeError("No dataset loaded. Call session.load(csv_path) first.")

        mode = routing_mode or (
            "deterministic" if not use_llm else ("selective" if self.config.execution.selective_slm else "combined")
        )
        ctx = ExecutionContext(dataset_id=self.ingestion.dataset_id, question=question)
        ctx.record_event("workflow", f"Started analytical query (mode={mode})")

        if mode == "deterministic":
            ctx.slm_invoked = False
            ctx.routing_reason = "Explicit deterministic mode"
            interp = interpret_question(question, self.compact_profile, llm_client=None, context=ctx, use_llm=False)
            plan = plan_analysis(interp, self.compact_profile, self.registry, llm_client=None, context=ctx, use_llm=False)
            effective_use_llm = False
        elif mode == "selective":
            det_interp = interpret_question(question, self.compact_profile, llm_client=None, context=ctx, use_llm=False)
            need_slm, reason = should_invoke_slm(det_interp, self.compact_profile, self.registry)
            ctx.slm_invoked = need_slm
            ctx.routing_reason = reason
            ctx.record_event("routing", reason)
            if need_slm:
                interp = interpret_question(question, self.compact_profile, llm_client=self.llm_client, context=ctx, use_llm=True)
                plan = plan_analysis(
                    interp,
                    self.compact_profile,
                    self.registry,
                    llm_client=self.llm_client,
                    context=ctx,
                    use_llm=True,
                    allow_deterministic_fallback=self.config.execution.allow_llm_fallback_to_deterministic,
                )
                effective_use_llm = True
            else:
                interp = det_interp
                plan = plan_analysis(interp, self.compact_profile, self.registry, llm_client=None, context=ctx, use_llm=False)
                effective_use_llm = False
        else:
            # 'combined' or 'slm_only'
            allow_fb = self.config.execution.allow_llm_fallback_to_deterministic if mode == "combined" else False
            ctx.slm_invoked = True
            ctx.routing_reason = f"Explicit {mode} mode"
            interp = interpret_question(question, self.compact_profile, llm_client=self.llm_client, context=ctx, use_llm=True)
            plan = plan_analysis(
                interp,
                self.compact_profile,
                self.registry,
                llm_client=self.llm_client,
                context=ctx,
                use_llm=True,
                allow_deterministic_fallback=allow_fb,
            )
            effective_use_llm = True

        results: list[AnalysisResult] = []
        if plan.decision == "recommend_analysis":
            for step in plan.steps[: self.config.execution.max_workflow_steps]:
                if ctx.cancelled:
                    break
                res = execute_blueprint(
                    blueprint_id=step.blueprint_id,
                    parameters=step.parameters,
                    df=self.ingestion.dataframe,
                    profile=self.profile,
                    dataset_id=self.ingestion.dataset_id,
                    registry=self.registry,
                    result_cache=self.result_cache if self.config.cache.enabled else None,
                    context=ctx,
                    profiling_config=self.config.profiling,
                    max_retries=self.config.execution.max_retries_per_step,
                )
                results.append(res)

        visualizations = self._maybe_generate_visualizations(results, ctx)

        explanation = generate_response(
            question,
            self.compact_profile,
            results,
            llm_client=self.llm_client if effective_use_llm else None,
            context=ctx,
            use_llm=effective_use_llm,
            clarification_message=plan.clarification_message if plan.decision == "request_information" else None,
            abstention_reason=plan.rationale if plan.decision == "abstain" else None,
            quality_report=self.quality_report,
        )

        self.history.record(
            ExecutionHistoryEntry(
                execution_id=ctx.execution_id,
                dataset_id=self.ingestion.dataset_id,
                question=question,
                intent=interp.intent,
                selected_blueprints=[s.blueprint_id for s in plan.steps],
                rationale=plan.rationale,
                success=(
                    all(r.status.value != "failed" for r in results)
                    if results
                    else plan.decision in ("request_information", "abstain")
                    or (interp.intent == "data_quality" and plan.decision == "recommend_analysis")
                ),
            )
        )

        return build_analysis_report(
            question=question,
            dataset_id=self.ingestion.dataset_id,
            quality_report=self.quality_report,
            results=results,
            explanation=explanation,
            metrics=ctx.to_metrics_dict(),
            visualizations=visualizations,
            plan={
                "decision": plan.decision,
                "source": plan.source,
                "rationale": plan.rationale,
                "clarification_message": plan.clarification_message,
                "steps": [{"blueprint_id": s.blueprint_id, "parameters": s.parameters} for s in plan.steps],
            },
        )
