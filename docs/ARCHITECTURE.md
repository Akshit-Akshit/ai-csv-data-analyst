# Architecture Overview — AI CSV Data Analyst

## 1. Purpose & Design Philosophy

AI CSV Data Analyst is a local-first, deterministic, blueprint-driven autonomous data analysis system powered by a locally hosted Small Language Model (SLM, e.g. `qwen3.5:0.8b` via Ollama or any OpenAI-compatible local endpoint).

The architecture enforces a strict separation of responsibilities:

- **Deterministic Python Engine**: Handles all CSV ingestion, parsing, profiling, data-quality assessment, statistical computing, hypothesis testing, regression, visualization, and invariant validation.
- **Analytical Blueprint Library**: Versioned, testable, self-describing analytical procedures with explicit prerequisites, assumptions, parameter schemas, and validation rules.
- **SLM Intelligence Layer**: Interprets natural-language questions, inspects compact dataset profiles, selects blueprints, configures parameters, and explains validated findings in plain language—without generating arbitrary Python code or receiving entire raw CSV files.
- **Orchestration & Validation Layer**: Coordinates multi-step workflows, resolves dependencies, enforces whitelist execution, validates numerical outputs, and records auditable execution history.

## 2. Layered Package Architecture

```text
src/ai_csv_data_analyst/
├── core/            # Shared config, exceptions, schemas, execution context, artifacts
├── ingestion/       # Pandas-backed CSV ingestion, encoding/delimiter detection, validation
├── profiling/       # Semantic column classification, identifier/datetime detection, DatasetProfile
├── quality/         # Context-aware data-quality rules, anomaly separation, transparent scoring
├── statistics/      # Descriptive stats, frequencies, distributions, correlations, validation
├── analytics/       # Outliers, probability, hypothesis tests, regression, group comparisons
├── blueprints/      # Blueprint schemas, loader, validator, matcher, registry
├── intelligence/    # Provider-independent local LLM client, prompt/context builders, planners
├── orchestration/   # Workflow engine, task router, dependency resolver, execution & retry
├── visualization/   # Variable-aware chart selector & matplotlib plot generator
├── reporting/       # Structured report builder, summary generator, evidence formatter
├── memory/          # Dataset cache, result cache, execution history, analytical memory
└── interfaces/      # Unified CLI & programmatic Python API
```

### Backward-Compatibility Preservation

Existing top-level modules (`loader.py`, `profiler.py`, `parser.py`, `types_and_roles.py`, `diagnostics.py`, `config.py`, `app.py`) remain intact and export all existing public symbols (`load_csv`, `profile_csv`, `DatasetProfile`, `ColumnStats`, `ProfilingConfig`, `LoadError`, etc.) so all 88 existing tests and downstream callers continue to work seamlessly.

## 3. Execution Lifecycle

```text
User Query + CSV Path
   │
   ▼
[Ingestion] ──► IngestionResult + DataFrame (immutable source)
   │
   ▼
[Profiling] ──► DatasetProfile (physical types + semantic roles + invariant counts)
   │
   ▼
[Data Quality] ──► QualityReport (errors vs warnings vs statistical anomalies)
   │
   ▼
[SLM Question Interpretation & Planning] (compact profile context, progressive expansion)
   │
   ▼
[Blueprint Discovery & Applicability Validation]
   │
   ▼
[Deterministic Execution via Controlled Registry]
   │
   ▼
[Result Validation] (sample size, denominators, assumptions, p-value ranges)
   │
   ▼
[SLM Interpretation & Response Generation] (evidence, uncertainty, limitations, next steps)
```

## 4. Key Engineering Invariants

1. **No LLM-computed numbers**: All numerical outputs originate from deterministic Python/NumPy/SciPy/Pandas/Statsmodels routines.
2. **Source immutability**: Source CSV files and loaded raw values are never silently modified, normalized, or dropped.
3. **Cell accounting invariant**: Every profiled column satisfies `N_source = N_valid + N_missing + N_invalid + N_unclassified`.
4. **Whitelist-only execution**: The SLM selects from registered `blueprint_id`s; arbitrary code execution is never permitted.
5. **Token efficiency**: Progressive context expansion (Overview → Relevant Columns → Summaries → Diagnostics) keeps prompts compact for 0.8B–3B local SLMs.
