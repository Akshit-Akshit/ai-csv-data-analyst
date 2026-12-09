# Module Specification — AI CSV Data Analyst

## Core (`core/`)
- `config.py`: `AnalystConfig` (wraps `ProfilingConfig`, `LLMRuntimeConfig`, `ExecutionConfig`, `CacheConfig`).
- `exceptions.py`: Typed exception hierarchy (`AnalystError`, `IngestionError`, `ValidationError`, `BlueprintError`, `OrchestrationError`, `LLMError`).
- `schemas.py`: Base structured result contracts (`AnalysisResult`, `ValidationReport`, `ExecutionAuditRecord`).
- `execution_context.py`: Per-run state, execution ID, timings, token counters, and audit trail.
- `artifact_manager.py`: Safe persistence for generated charts, reports, and JSON exports.

## Ingestion (`ingestion/`)
- `encoding_detector.py`: Wraps `_detect_encoding_and_peek` with BOM and fallback reporting.
- `delimiter_detector.py`: Deterministic delimiter sniffing across `,`, `;`, `\t`, `|`.
- `ingestion_validator.py`: Validates file existence, size limits, headers, row widths, and Pandas parse consistency.
- `csv_loader.py`: Produces `IngestionResult` containing `DataFrame`, `LoadedCSV` compatibility handle, metadata, warnings, and errors; supports chunking/sampling for large files.

## Profiling (`profiling/`)
- `column_classifier.py`, `semantic_classifier.py`, `identifier_detector.py`, `datetime_detector.py`: Modular semantic classification, binary/ordinal/free-text/constant/high-cardinality detection.
- `dataset_profiler.py`: Produces `DatasetProfile` (backward-compatible) and compact profile views for SLM context.

## Quality (`quality/`)
- `quality_schemas.py`: `QualityIssue`, `QualityReport`, `QualitySeverity`, `QualityCategory`.
- `missing_value_analyzer.py`, `duplicate_detector.py`, `invalid_value_detector.py`, `range_validator.py`, `sparsity_analyzer.py`, `quality_scorer.py`: Context-aware checks separating data errors, warnings, and statistical anomalies with transparent weighted scoring.

## Statistics (`statistics/`) & Analytics (`analytics/`)
- `descriptive_statistics.py`, `frequency_analysis.py`, `distribution_analysis.py`, `correlation_analysis.py`, `statistical_validation.py`.
- `outlier_analysis.py`, `probability_analysis.py`, `hypothesis_testing.py`, `regression_analysis.py`, `group_comparison.py`, `association_analysis.py`.

## Blueprints (`blueprints/`)
- `blueprint_schemas.py`, `blueprint_loader.py`, `blueprint_validator.py`, `blueprint_matcher.py`, `blueprint_registry.py`.

## Intelligence (`intelligence/`) & Orchestration (`orchestration/`)
- `llm_client.py`, `model_manager.py`, `prompt_manager.py`, `context_builder.py`, `question_interpreter.py`, `analytical_planner.py`, `blueprint_selector.py`, `result_interpreter.py`, `response_generator.py`, `structured_output_parser.py`.
- `workflow_engine.py`, `task_router.py`, `dependency_resolver.py`, `execution_manager.py`, `result_validator.py`, `retry_manager.py`.

## Visualization (`visualization/`), Reporting (`reporting/`), Memory (`memory/`), Interfaces (`interfaces/`)
- `chart_selector.py`, `plot_generator.py`, `chart_schemas.py`.
- `report_builder.py`, `summary_generator.py`, `evidence_formatter.py`.
- `dataset_cache.py`, `result_cache.py`, `execution_history.py`, `analytical_memory.py`.
- `cli.py`, `api.py`.
