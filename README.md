# AI CSV Data Analyst

A deterministic, local-first CSV ingestion, data-integrity, and statistical profiling engine built as the foundation for an autonomous, blueprint-driven AI data analyst.

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://python.org)
[![Zero External Runtime Dependencies](https://img.shields.io/badge/runtime%20dependencies-zero%20(stdlib%20only)-success.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests Passing](https://img.shields.io/badge/tests-109%2B%20passed-brightgreen.svg)](tests/)
[![Blueprints](https://img.shields.io/badge/blueprints-16%20validated-blue.svg)](src/ai_csv_data_analyst/blueprints/blueprint_registry.py)

---

## 1. Overview & Project Philosophy

The **AI CSV Data Analyst** project bridges the gap between raw, messy tabular data and trustworthy autonomous analytical reasoning. 

While large language models (LLMs) can write code, unconstrained code generation over unfamiliar datasets frequently causes subtle data distortions, silent type coercion, hallucinated relationships, and heavy computational latency. The AI CSV Data Analyst replaces guesswork with a **two-tier architecture**:

1. **A Deterministic Data Foundation (Core Engine)**: A zero-external-dependency Python engine that parses, validates, reconciles, and profiles CSV files with mathematical precision, auditable rules, and comprehensive diagnostics.
2. **A Blueprint-Driven Orchestration Layer (SLM Vision)**: A specialized small language model (SLM) that translates natural-language questions into structured plans, retrieves reusable, pre-validated analytical blueprints, invokes trusted deterministic execution, and explains the findings in plain language.

```mermaid
flowchart TD
    CSV["Raw CSV Dataset\n(Unknown Encoding, Dirty Data)"] --> Ingestion["Ingestion Engine\n(Encoding Sniffing, Delimiter Sniffing,\nWidth & Header Diagnostics)"]
    Ingestion --> Parser["Auditable Rule Parsers\n(Numeric, Datetime, Boolean,\nMissing Sentinel Token Engine)"]
    Parser --> TypeRole["Dual-Layer Type System\nPhysical Type (Storage) vs.\nSemantic Role (Analysis)"]
    TypeRole --> Profiler["Statistical & Relational Profiler\n(Cell Reconciliation Invariant,\nTukey Outliers, Relational Keys,\nDate Disambiguation)"]
    Profiler --> JSON["Structured Audit Profile\n(DatasetProfile JSON)"]
    
    subgraph BlueprintLayer ["Long-Term Blueprint Architecture (VISION.md)"]
        JSON --> SLM["Specialized Small Language Model\n(SLM Analytical Planner)"]
        SLM --> Blueprints["Analytical Blueprint Library\n(Reusable, Validated Procedures)"]
        Blueprints --> Execution["Deterministic Sandbox Execution"]
        Execution --> Validation["Invariant & Result Verification"]
        Validation --> Explanation["Natural Language Findings & Limitations"]
    end
```

> [!NOTE]
> The core profiling and data-integrity engine requires **zero external runtime dependencies**—it executes entirely on the Python 3.10+ Standard Library (`csv`, `math`, `statistics`, `datetime`, `re`, `json`, `dataclasses`, `pathlib`).

---

## 2. Core Subsystems & Architecture

### A. Streamed Ingestion & Structural Diagnostics ([`loader.py`](file:///home/akshit/ai-csv-data-analyst/src/ai_csv_data_analyst/loader.py), [`diagnostics.py`](file:///home/akshit/ai-csv-data-analyst/src/ai_csv_data_analyst/diagnostics.py))
- **File Classification**: Differentiates empty 0-byte files, whitespace-only files, header-only files, and valid data tables.
- **Robust Encoding Sniffing**: Non-redundant multi-encoding probing across `utf-8-sig`, `utf-8`, `latin-1`, `cp1252`, and `iso-8859-1` with automatic UTF-8 byte order mark (BOM) handling.
- **Delimiter Auto-Detection**: Probes common candidate delimiters (`,`, `;`, `\t`, `|`) with fallback guarantees.
- **Strict vs. Tolerant Modes**:
  - `strict_mode=False` (default): Preserves malformed records, pads field deficits with missing indicators, captures surplus fields into structured diagnostics, and retains the complete original row count.
  - `strict_mode=True`: Halts immediately upon encountering width anomalies with actionable line-numbered [`LoadError`](file:///home/akshit/ai-csv-data-analyst/src/ai_csv_data_analyst/loader.py#L32) diagnostics.
- **Header Analysis**: Sanitizes leading/trailing whitespace, detects duplicate and blank headers, and resolves header collisions deterministically without silent column overwrites.

### B. Auditable Rule-Based Parsing ([`parser.py`](file:///home/akshit/ai-csv-data-analyst/src/ai_csv_data_analyst/parser.py))
Every parsed cell returns a [`ParseResult`](file:///home/akshit/ai-csv-data-analyst/src/ai_csv_data_analyst/parser.py#L21) containing whether it was valid, the raw string, the parsed object, the exact rule applied, and any detected ambiguity:
- **Numerics**: Integers, standard floats, exponential notations, currency prefixes/suffixes (`₹`, `$`, `€`, `£`, `¥`), percentage strings (`%`), thousand-separator variants (`1,234.56` vs. `1.234,56`), and ambiguous comma decimals (`12,5`).
- **Non-Finite Number Rejection**: `NaN`, `+Inf`, `-Inf`, and `Infinity` are classified explicitly as `invalid` values—they are **never** silently coerced into zeros, missing tokens, or valid floats.
- **Datetimes**: ISO 8601 strings (`YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SS`), slash/dash separated dates (`DD/MM/YYYY`, `MM/DD/YYYY`), calendar validity checks (e.g. rejecting February 30), and format ambiguity detection.
- **Booleans**: Auditable parsing of boolean variants (`true`/`false`, `yes`/`no`, `1`/`0`, `t`/`f`).
- **Month-Year Tokens**: Standalone parsing of period tokens like `Feb-2019`, `February 2019`, or `2019-02` for contextual cross-referencing.

### C. Dual-Layer Type System: Physical Types vs. Semantic Roles ([`types_and_roles.py`](file:///home/akshit/ai-csv-data-analyst/src/ai_csv_data_analyst/types_and_roles.py))
Traditional profiling tools conflate the storage type of a column with its analytical role. AI CSV Data Analyst explicitly separates them:

| Physical Type (`PhysicalType`) | Semantic Role (`SemanticRole`) | Example Column | Analytical Impact |
| :--- | :--- | :--- | :--- |
| `INTEGER` | `IDENTIFIER` | `Patient_ID`, `S_No`, `Zip_Code` | **Suppresses** mean, std dev, and quartiles; tracks candidate key viability |
| `INTEGER` | `MEASURE` | `Heart_Rate`, `Revenue`, `Age` | **Computes** mean, median, std dev, quartiles, and Tukey IQR outlier candidates |
| `STRING` | `IDENTIFIER` | `MRD_No`, `UUID`, `SKU` | Evaluates repeated visits, uniqueness ratio, and entity linkage |
| `STRING` | `CATEGORY` | `Gender`, `Department`, `Tier` | Tracks cardinality ratio and frequency distributions |
| `DATETIME` | `TIMESTAMP` | `Admission_Date`, `Created_At` | Computes temporal span, coverage days, and chronological ordering |
| `STRING` | `URL` | `image_url`, `product_link` | Validates URI schemes; checks for candidate resource keys |
| `BOOLEAN` | `BOOLEAN_FLAG` | `is_churned`, `has_insurance` | Evaluates class balance and binary distribution |

- **Heuristic Evidence**: Inspects sequential integer continuity (`is_sequential`), leading-zero formatting (e.g. `"00123"`), regex name matching (`_ID_NAME_RE`, `_TIME_NAME_RE`), and uniqueness ratios.

### D. Invariant Value Accounting & Statistical Profiler ([`profiler.py`](file:///home/akshit/ai-csv-data-analyst/src/ai_csv_data_analyst/profiler.py))
- **Mathematical Invariant Reconciliation**:
  Every column's cells are classified into mutually exclusive sets:
  $$N_{\text{source}} = N_{\text{valid}} + N_{\text{missing}} + N_{\text{invalid}} + N_{\text{unclassified}}$$
  where:
  $$N_{\text{missing}} = N_{\text{blank}} + N_{\text{sentinel}}$$
  The engine asserts `is_reconciled == True` across all columns.
- **Configurable Missing Tokens**: Global and per-column sentinel tokens (e.g. `NA`, `N/A`, `null`, `EMPTY`, `NILL`, `-`) distinguish configured sentinels from blank whitespace cells without altering the original strings.
- **Numeric Statistics & Tukey IQR Outliers**:
  - Bessel-corrected sample standard deviation ($s = \sqrt{\frac{1}{N-1}\sum (x_i - \bar{x})^2}$).
  - Deterministic inclusive quantiles (Q1, Median, Q3).
  - Tukey boxplot outlier candidate boundaries:
    $$[\text{Q1} - 1.5 \times \text{IQR}, \quad \text{Q3} + 1.5 \times \text{IQR}]$$
    Candidates are surfaced for investigation rather than destructive auto-cleaning.
- **Context-Aware Datetime Resolution**:
  - Resolves ambiguous date formats (such as `03/04/2021`) by searching for unambiguous dates in the column, matching admission dates against explicit `month_year` columns, and enforcing chronological sanity (e.g. Discharge Date $\ge$ Admission Date).
  - If a column's dates remain ambiguous and lacks decisive context, the engine **withholds definitive min/max timestamps** (`definitive_min_date: None`) and issues an audit warning rather than guessing.
- **Relational Structure & Candidate Keys**:
  - Single-column candidate keys (100% unique values and 0 missing cells).
  - Bounded composite keys (combinations of 2 columns with uniqueness guarantees, bounded to prevent combinatorial explosion on wide tables).
  - Constant column detection.
- **Duplicate Row Metrics**:
  - Distinguishes **excess duplicate rows** (rows that would be removed by a unique deduplication pass: $\sum (c_i - 1)$) from **rows participating in duplicate groups** ($\sum c_i$ for $c_i > 1$).
- **Audit Provenance**:
  - Tracks package version, active git commit hash, resolved filesystem module path, python version, file SHA-256 fingerprint, timestamp, and effective configuration.

### E. Modular Blueprint Architecture, Selective SLM Routing & Benchmark V1.0
The project has been migrated to a full modular blueprint-driven analytical engine (`src/ai_csv_data_analyst/`):
- **16 Validated Analytical Blueprints** ([`blueprint_registry.py`](src/ai_csv_data_analyst/blueprints/blueprint_registry.py)): `descriptive_stats_numeric`, `categorical_frequency`, `distribution_analysis`, `outlier_detection`, `bivariate_correlation`, `correlation_matrix`, `group_comparison`, `one_sample_t_test`, `paired_t_test`, `chi_square_independence`, `linear_regression`, `logistic_regression`, `empirical_probability`, `conditional_probability`, `distribution_probability`, and `time_series_trend`.
- **Selective SLM Invocation (`Mode A / Mode B / Mode C`)** ([`analytical_planner.py`](src/ai_csv_data_analyst/intelligence/analytical_planner.py), [`workflow_engine.py`](src/ai_csv_data_analyst/orchestration/workflow_engine.py)): Bypasses local Ollama (`qwen3.5:0.8b`) on high-confidence column-grounded requests (Mode A), invokes the SLM on unfamiliar/indirect phrasing (Mode B), and enforces deterministic clarification/abstention (Mode C).
- **Date-Format Resolution Workflow**: Detects ambiguous `DD.MM.YYYY` / `DD/MM/YYYY` dates, prompts the user for clarification rather than guessing, and supports `AnalyticalSession.resolve_date_format(column, date_format)` for in-memory re-profiling and downstream `time_series_trend` analysis.
- **Regression Predictive Evaluation & Safety**: Separates in-sample OLS/logistic fit from held-out `train_test_split` + 5-fold CV (`MAE`, `MSE`, `RMSE`, `R²`, `Precision`, `Recall`, `F1`, `Confusion Matrix`, `ROC-AUC`), and blocks target leakage (`target_col in predictor_cols`).
- **Recursive Result Validation & Visualization**: Validates nested `p_value`/probability/CI/non-finite outputs, integrates `histogram`, `bar`, `scatter`, `line`, and grouped `box` plots into `AnalyticalSession.ask()` reports, and separates `DATA_ERROR`, `DATA_WARNING`, `SUSPICIOUS_OBSERVATION`, and `STATISTICAL_ANOMALY` in user-facing quality explanations.
- **Controlled Benchmark V1.0** ([`experiments/benchmark_base_vs_engine/`](experiments/benchmark_base_vs_engine/reports/benchmark_report.md)): Evaluated **240 paired tasks** across **12 datasets** (Dev=60, Val=60, Held-out=120) and **12 task families**:
  - **Integrated Engine vs Standalone Base `qwen3.5:0.8b`:** Final Answer Score **83.04 vs 41.79** (`+41.25` pts, 95% CI `[32.68, 49.39]`), Strict Task Success **65.42% vs 3.33%** (`+62.08` pp, McNemar $p < 10^{-6}$), Critical Errors **0.83% vs 57.08%**, Total Tokens **75,418 vs 553,324** (`-86.4%`).

### F. Isolated SLM Decision-Testing Harness ([`experiments/llm_decision_testing/`](experiments/llm_decision_testing/))
To evaluate how specialized small language models (such as `qwen3.5:0.8b` running locally via Ollama) interpret the structured JSON profiles produced by this engine, a strictly isolated experimentation environment is included:
- **Zero Impact on Production**: Treat all `src/`, `tests/`, and root project files as read-only.
- **Standard Library HTTP Client**: Communicates with OpenAI-compatible Ollama endpoints without external networking packages.
- **Deterministic Decision Schema**: Enforces strict JSON contracts, floating-point confidence intervals (`[0.0, 1.0]`), forbidden action penalties, and proper abstention when evidence is insufficient.
- **100% Test Suite Pass Rate**: Includes 17 unit tests verifying offline decision validation alongside an 8-case end-to-end evaluation suite.

---

## 3. Project Structure

```
ai-csv-data-analyst/
├── src/ai_csv_data_analyst/             # Modular Blueprint Analytical Engine
│   ├── analytics/                       # Hypothesis tests, regression, outliers, probability, time-series
│   ├── blueprints/                      # 16 versioned blueprints, matcher, applicability & param validators
│   ├── core/                            # Config, schemas, execution context, artifact manager, exceptions
│   ├── ingestion/                       # Pandas-backed CSV ingestion, encoding/delimiter detection
│   ├── intelligence/                    # Local Ollama client, selective planner, interpreter, parser, responder
│   ├── interfaces/                      # Public Python API (analyze_csv) & CLI (--ask)
│   ├── memory/                          # Config-hashed DatasetCache, ResultCache, ExecutionHistory
│   ├── orchestration/                   # AnalyticalSession, execution_manager, recursive result_validator
│   ├── profiling/                       # Semantic classifier, datetime/identifier detectors, compact profiles
│   ├── quality/                         # Context-aware data-quality scorer (errors vs warnings vs anomalies)
│   ├── reporting/                       # Structured auditable report builder
│   ├── statistics/                      # Descriptive stats, distribution fitting, correlations, frequency
│   ├── visualization/                   # Chart selector & Matplotlib generator (hist, bar, scatter, line, box)
│   └── ...                              # Core stdlib loader, parser, profiler, types_and_roles, app
├── tests/                               # Core + Modular Verification Suite (109+ pytest tests)
│   ├── blueprints/                      # Blueprint registry & applicability tests
│   ├── integration/                     # End-to-end AnalyticalSession, caching, visualization, CLI tests
│   ├── llm/                             # Structured output parsing & SLM fallback tests
│   ├── unit/                            # Ingestion, quality, statistics, Milestone 9 & 10 tests
│   └── ...                              # Core loader, profiler, CLI, and invariant tests
├── experiments/
│   ├── llm_decision_testing/            # Standalone Qwen 3.5 0.8B Decision-Testing Harness
│   └── benchmark_base_vs_engine/        # Benchmark V1.0: Base Qwen vs Integrated Engine (240 cases, 12 datasets)
├── demo_data/                           # Real-world benchmark datasets
├── POST_MIGRATION_AUDIT.md              # Post-migration audit + Milestone 9 & 10 results
├── VISION.md                            # Architectural blueprint for the autonomous SLM analyst
├── pyproject.toml                       # Build configuration and dependencies
└── README.md                            # Complete project guide and reference
```

---

## 4. Installation & Setup

### Requirements
- Python **3.10** or higher
- Linux, macOS, or Windows

### Step 1: Clone the Repository
```bash
git clone https://github.com/Akshit-Akshit/ai-csv-data-analyst.git
cd ai-csv-data-analyst
```

### Step 2: Create a Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### Step 3: Install the Package

**Core Engine (No external runtime packages):**
```bash
pip install -e "."
```

**With Development & Testing Dependencies (`pytest`):**
```bash
pip install -e ".[dev]"
```

---

## 5. Command-Line Interface (CLI)

The CLI can be invoked using either `ai-csv-data-analyst` or `python -m ai_csv_data_analyst`.

### CLI Arguments & Options

| Flag | Parameter | Description |
| :--- | :--- | :--- |
| `<csv_file>` | File Path | **Required**. Path to the CSV file to analyze. |
| `--json` | Flag | Output full, structured profile as machine-readable JSON. |
| `--validate` | Flag | Fast structural validation only (checks encoding, headers, width without computing statistics). |
| `--strict` | Flag | Enforces strict validation: raises an error on surplus/deficit record width anomalies. |
| `--tolerant` | Flag | **Default**. Tolerates record width issues; logs them as structural diagnostics. |
| `--delimiter` | `<delim>` | Specify field delimiter (e.g. `,`, `;`, `\t`, `\|`) or `'auto'` for sniffing. Default: `,`. |
| `--encoding` | `<enc>` | Force an encoding (e.g. `utf-8`, `latin-1`, `cp1252`). Default: auto-sniff with fallbacks. |
| `--missing-tokens` | `<t1,t2,...>` | Comma-separated global missing-value tokens (e.g. `NA,N/A,null,EMPTY,-`). |
| `--col-missing-tokens`| `<col:t1,t2;...>` | Per-column missing-value tokens (e.g. `Age:999,NA;Income:-1`). |
| `--ask "<query>"` | String | Answer a natural-language analytical question using validated blueprints. |
| `--no-llm` | Flag | Force deterministic planning & explanation without calling a local SLM. |
| `--help`, `-h` | Flag | Display CLI options and usage instructions. |

### CLI Usage Examples

```bash
# 1. Standard text profiling summary to terminal
python -m ai_csv_data_analyst demo_data/amazon_extracted/amazon.csv

# 2. Generate complete machine-readable JSON profile
python -m ai_csv_data_analyst demo_data/amazon_extracted/amazon.csv --json > profile.json

# 3. Quick structural validation
python -m ai_csv_data_analyst demo_data/amazon_extracted/amazon.csv --validate

# 4. Strict structural check (fails on row-width discrepancies)
python -m ai_csv_data_analyst data.csv --strict --validate

# 5. Auto-sniff delimiter with custom missing sentinel tokens
python -m ai_csv_data_analyst sales.csv --delimiter auto --missing-tokens "NA,null,UNKNOWN,-" --json

# 6. Column-specific missing token overrides
python -m ai_csv_data_analyst survey.csv --col-missing-tokens "age:999,NA;income:None,MISSING"
```

---

## 6. Python API Reference

The package exposes a clean, modular Python API:

```python
from pathlib import Path
from ai_csv_data_analyst import (
    load_csv,
    profile_csv,
    ProfilingConfig,
    infer_column_type_and_role,
    parse_numeric_auditable,
)

# 1. Custom Profiling Configuration
config = ProfilingConfig(
    strict_mode=False,
    missing_tokens=("NA", "N/A", "null", "EMPTY"),
    per_column_missing_tokens={"salary": ("999999", "NILL")},
    iqr_outlier_factor=1.5,
)

# 2. Ingest and Validate
loaded = load_csv("customers.csv", config=config)
print(f"Loaded {loaded.row_count} rows across {loaded.column_count} columns.")
for diag in loaded.structural_diagnostics:
    print(f"[{diag.severity.value}] Line {diag.line_number}: {diag.message}")

# 3. Profile Dataset
profile = profile_csv("customers.csv", config=config)

# Overview metrics
print(f"Duplicate rows (excess): {profile.overview['excess_duplicate_rows']}")
print(f"Unique rows: {profile.overview['unique_rows']}")

# Column-level inspection
for col_name, stats in profile.column_profiles.items():
    print(f"\n--- Column: {col_name} ---")
    print(f"Physical Type : {stats.physical_type}")
    print(f"Semantic Role : {stats.semantic_role} (Confidence: {stats.type_confidence:.2f})")
    
    # Invariant classification counts
    if stats.value_counts:
        print(f"Cells: {stats.value_counts.source_cell_count} total | "
              f"{stats.value_counts.valid_count} valid | "
              f"{stats.value_counts.missing_count} missing ({stats.value_counts.blank_missing_count} blank, {stats.value_counts.sentinel_missing_count} sentinel)")
        assert stats.value_counts.is_reconciled
        
    # Semantic measures get numeric stats and outlier bounds
    if stats.numeric_stats:
        print(f"Mean: {stats.numeric_stats['mean']:.2f}, StdDev: {stats.numeric_stats['std_dev']:.2f}")
        print(f"IQR Outliers: {stats.outlier_stats['candidate_count']} candidates")
        
    # Identifiers suppress measure stats to avoid invalid mathematical operations
    if stats.identifier_stats:
        print(f"Candidate Key: {stats.identifier_stats['is_candidate_key']}, Sequential: {stats.identifier_stats['is_sequential']}")

# Relational Structure
print("\nRelational Keys Detected:")
print(f"Single Keys: {profile.relational_analysis['candidate_single_keys']}")
print(f"Composite Keys: {profile.relational_analysis['candidate_composite_keys']}")
```

---

## 7. JSON Output Schema Specification

When executed with `--json` or exported via `profile.to_dict()`, the engine emits the following comprehensive schema:

```json
{
  "file_path": "demo_data/amazon_extracted/amazon.csv",
  "row_count": 1465,
  "column_count": 16,
  "headers": ["product_id", "product_name", "discounted_price", "..."],
  "overview": {
    "rows": 1465,
    "columns": 16,
    "headers": ["product_id", "product_name", "..."],
    "numeric_columns": 5,
    "categorical_columns": 1,
    "text_columns": 10,
    "duplicate_rows": 0,
    "excess_duplicate_rows": 0,
    "rows_in_duplicate_groups": 0,
    "unique_rows": 1465,
    "total_size_bytes": 4744481,
    "file_type": "data_csv",
    "package_version": "0.1.0",
    "module_path": "/home/.../src/ai_csv_data_analyst/__init__.py"
  },
  "columns": {
    "discounted_price": {
      "inferred_type": "numeric",
      "physical_type": "float",
      "semantic_role": "measure",
      "type_confidence": 1.0,
      "type_evidence": {
        "numeric_ratio": 1.0,
        "is_sequential": false,
        "is_id_name": false
      },
      "missing_count": 0,
      "missing_percentage": 0.0,
      "valid_count": 1465,
      "distinct_count": 550,
      "has_high_cardinality": true,
      "is_empty": false,
      "value_classification": {
        "source_cell_count": 1465,
        "valid_count": 1465,
        "missing_count": 0,
        "blank_missing_count": 0,
        "sentinel_missing_count": 0,
        "invalid_count": 0,
        "unclassified_count": 0,
        "missing_rate": 0.0,
        "invalid_rate": 0.0,
        "is_reconciled": true
      },
      "numeric_stats": {
        "count": 1465,
        "mean": 3125.31,
        "median": 799.0,
        "std_dev": 6944.30,
        "min": 39.0,
        "max": 77990.0,
        "q1": 325.0,
        "q3": 1999.0,
        "range": 77951.0
      },
      "outlier_stats": {
        "method": "iqr",
        "factor": 1.5,
        "iqr": 1674.0,
        "lower_bound": -2186.0,
        "upper_bound": 4510.0,
        "candidate_count": 217,
        "candidate_rate": 0.148123,
        "note": "Outlier candidates for investigation; not automatically classified as errors"
      },
      "text_stats": {
        "distinct_count": 550,
        "most_frequent_values": [{"value": "₹199", "count": 53}],
        "min_length": 3,
        "max_length": 9,
        "mean_length": 4.95
      },
      "datetime_stats": null,
      "identifier_stats": null
    }
  },
  "summary": {
    "total_rows": 1465,
    "total_columns": 16,
    "total_missing_cells": 0,
    "missing_percentage": 0.0,
    "duplicate_row_count": 0,
    "rows_in_duplicate_groups": 0,
    "unique_rows": 1465
  },
  "quality_issues": [
    {
      "type": "outlier_candidates",
      "column": "discounted_price",
      "message": "Column 'discounted_price' has 217 candidate outliers based on 1.5x IQR"
    }
  ],
  "relational_analysis": {
    "candidate_single_keys": ["product_link"],
    "candidate_composite_keys": [],
    "constant_columns": [],
    "skipped_checks": null
  },
  "provenance": {
    "schema_version": "1.0.0",
    "package_version": "0.1.0",
    "module_path": "/home/.../src/ai_csv_data_analyst/__init__.py",
    "git_commit": "84c2d3e",
    "python_version": "3.14.4",
    "generated_at": "2026-10-22T08:04:51.069245",
    "file_fingerprint": "f2e0f2469250210171a5c05cd63c0a71c157d95c1ed4864d201d75d40070bfb8",
    "metrics_mode": "exact",
    "effective_config": {
      "strict_mode": false,
      "delimiter": ",",
      "encoding": "utf-8-sig",
      "missing_tokens": [],
      "per_column_missing_tokens": {},
      "decimal_separator": "."
    }
  },
  "structural_diagnostics": []
}
```

---

## 8. Verification & Testing

The project maintains extensive test coverage across unit tests, edge-case invariants, real-world demo datasets, and decision-testing suites.

### Running Core & Modular Tests (109+ Tests)
```bash
# Run the complete unit/integration suite (excluding multi-GB demo_data scan)
pytest -q --ignore=tests/test_demo_data.py

# Run Milestone 9 & 10 repair and generalisation tests
pytest -v tests/unit/test_milestone9_repairs.py tests/unit/test_milestone10_generalisation.py

# Run Benchmark V1.0 integrity tests
pytest -v experiments/benchmark_base_vs_engine/tests/
```

### Running Isolated LLM Decision-Testing Suite (17 Tests)
```bash
# Run offline schema and semantic validator tests
pytest experiments/llm_decision_testing/tests/

# Run the offline test runner
python3 experiments/llm_decision_testing/run_experiment.py --offline

# Run the 8-case suite against local Ollama Qwen 3.5 0.8B (requires local Ollama server)
python3 experiments/llm_decision_testing/run_experiment.py --suite
```

---

## 9. Vision & Roadmap

For a comprehensive explanation of the long-term system architecture, consult [**`VISION.md`**](file:///home/akshit/ai-csv-data-analyst/VISION.md).

### Planned Milestones
- [x] **Phase 1: Deterministic CSV Ingestion & Structural Diagnostics** (Encoding fallbacks, width checks, header deduplication).
- [x] **Phase 2: Auditable Parsing & Dual-Layer Types** (Physical storage vs. semantic analytical roles, invariant reconciliation).
- [x] **Phase 3: Contextual Date Disambiguation & Relational Keys** (Admission/discharge alignment, Tukey IQR outlier candidates).
- [x] **Phase 4: Isolated LLM Decision-Testing Harness** (Benchmarking Qwen 3.5 0.8B on structured profile consumption).
- [x] **Phase 5: Persistent Analytical Blueprint Library** (16 versioned, validated procedures covering descriptive stats, distributions, outliers, correlation, hypothesis tests, regression, probability, and time-series trends).
- [x] **Phase 6: Controlled Execution & Validation Layer** (Whitelist-only execution, selective SLM routing, recursive post-execution validation, visualization, caching, date-format resolution, and `AnalyticalSession` orchestration).
- [x] **Phase 7: Controlled Comparative Benchmark V1.0** (240 paired cases across 12 datasets & 12 task families comparing Base Qwen vs Integrated Engine vs Deterministic Control).
- [ ] **Phase 8: SLM Fine-Tuning** (Instruction-tuning specialized SLMs on blueprint retrieval and non-destructive reasoning).

---

## 10. License & Contributing

- **License**: MIT License. See [LICENSE](LICENSE) for details.
- **Author**: Akshit ([GitHub](https://github.com/Akshit-Akshit))
- **Contributions**: Pull requests and issue reports are welcome. Please ensure that all `pytest` checks pass before submitting PRs.
