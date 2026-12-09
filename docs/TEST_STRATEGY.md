# Test Strategy — AI CSV Data Analyst

## 1. Test Categories

1. **Regression Tests (`tests/test_*.py` + `tests/regression/`)**:
   - Preserve all 88 existing tests covering `loader.py`, `profiler.py`, `parser.py`, `types_and_roles.py`, `app.py`, and `demo_data/amazon_extracted/amazon.csv`.
2. **Unit Tests (`tests/unit/`)**:
   - Ingestion (BOM, encodings, delimiters, empty/header-only, malformed rows, currency strings, chunking).
   - Profiling (binary, ordinal, identifier, datetime, constant, high-cardinality, semantic roles).
   - Quality (negative age, invalid percentages, impossible dates, sparsity, duplicates, scoring transparency).
   - Statistics & Analytics (descriptive stats, skewness/kurtosis, normality, distribution fitting, IQR/Modified-Z/Z-score outliers, probability, t-tests, ANOVA, Welch ANOVA, Chi-square, Mann-Whitney/Kruskal-Wallis, linear/multiple/logistic regression, leakage/VIF).
   - Blueprints (loading, schema validation, applicability checks, parameter validation, execution).
   - Intelligence & Output Parsing (malformed JSON, invalid blueprint IDs, unknown columns, timeouts, abstention, progressive context token budgets).
   - Orchestration, Memory, Visualization, Reporting.
3. **Statistical Correctness Tests**:
   - Verify deterministic outputs against `scipy.stats`, `numpy`, and `statsmodels` reference values within floating-point tolerances (`1e-6` or `1e-4` where appropriate).
4. **Integration Tests (`tests/integration/`)**:
   - End-to-end pipeline: `CSV -> Ingestion -> Profiling -> Quality -> Question Interpretation -> Blueprint Selection -> Execution -> Result Validation -> Interpretation` using mocked SLM responses and deterministic fallback planning.
   - Optional live Ollama integration tests marked/skipped cleanly when Ollama is not running.
