# Migration Plan — AI CSV Data Analyst

## 1. Audit of Existing Repository

### Retained & Preserved Components
- `src/ai_csv_data_analyst/loader.py`: Streamed CSV loading, encoding sniffing (`utf-8-sig`, `utf-8`, `latin-1`, `cp1252`, `iso-8859-1`), delimiter sniffing, strict/tolerant row-width handling, header collision resolution.
- `src/ai_csv_data_analyst/parser.py`: Auditable cell-level parsers (`parse_numeric_auditable`, `parse_datetime_auditable`, `parse_boolean_auditable`, `parse_month_year_token`), non-finite rejection (`NaN`, `Inf`).
- `src/ai_csv_data_analyst/types_and_roles.py`: Dual-layer `PhysicalType` vs `SemanticRole` inference with heuristic evidence.
- `src/ai_csv_data_analyst/profiler.py`: Cell reconciliation invariant, Bessel-corrected stats, inclusive quantiles, Tukey IQR outliers, context-aware datetime disambiguation, candidate/composite key detection, provenance tracking.
- `src/ai_csv_data_analyst/diagnostics.py` & `config.py`: `ProfilingConfig`, `ColumnValueCounts`, `StructuralDiagnostic`.
- `tests/` (88 tests): Full regression baseline.
- `experiments/llm_decision_testing/`: Reference SLM decision contract and Ollama/OpenAI-compatible client patterns.

### Gaps Addressed by Transformation
1. **Pandas Ingestion Bridge**: Wrap/augment existing deterministic loader with a Pandas `DataFrame` ingestion layer (`IngestionResult`), chunked/sampled large-file support, and explicit ingestion warnings/errors.
2. **Independent Quality Engine**: Extract and expand quality rules (negative age, invalid percentages, impossible dates, sparse columns, mixed types, currency/token inconsistencies) with transparent scoring and error/warning/anomaly separation.
3. **Deterministic Statistics & Analytics**: Add comprehensive descriptive statistics, frequency/distribution analysis (normality, fitting checks), correlation/association, outlier methods (IQR, Modified Z-score, Z-score), probability, hypothesis testing (t-tests, ANOVA, Welch's ANOVA, Chi-square, non-parametric), regression (simple/multiple linear, logistic with leakage & VIF checks), and group comparisons.
4. **Blueprint Library**: Structured, versioned blueprints with applicability, parameter, and output validation.
5. **SLM Intelligence & Orchestration**: Provider-independent local LLM client, task-specific short prompts, progressive context builder, dependency-aware workflow engine, result validator, memory/caching, visualization, reporting, and unified CLI/API.

## 2. Incremental Migration Phases

| Phase | Scope | Compatibility Strategy |
| :--- | :--- | :--- |
| Phase 1 | Repository audit & architecture docs | Read-only audit; add `docs/` |
| Phase 2 | `core/` (config, exceptions, schemas, context, artifacts) | Extend `ProfilingConfig` without breaking existing fields |
| Phase 3 | `ingestion/` & `profiling/` | Wrap `loader.py` & `profiler.py`; expose `IngestionResult` & Pandas `DataFrame` |
| Phase 4 | `quality/` | New subsystem consuming `DatasetProfile` & `DataFrame` |
| Phase 5 | `statistics/` & `analytics/` | Deterministic NumPy/SciPy/Statsmodels/Pandas modules |
| Phase 6 | `blueprints/` | Registry, loader, validator, matcher, and 15+ tested blueprints |
| Phase 7 | `intelligence/` | Local LLM client + task-specific planners/interpreters |
| Phase 8 | `orchestration/` | Workflow engine, dependency resolver, result validator, retries |
| Phase 9 | `visualization/`, `reporting/`, `memory/` | Charts, reports, dataset/result caches, execution history |
| Phase 10 | `interfaces/`, docs, comprehensive test suite | Preserve `app.py` flags; add `--ask` / interactive query support |
