# POST-MIGRATION IMPLEMENTATION AUDIT

**Repository:** `ai-csv-data-analyst`  
**Branch:** `feat/modular-blueprint-architecture`  
**Audit Date:** 2026-12-06  
**Local LLM Tested:** Ollama (`0.40.8`) with `qwen3.5:0.8b` at `http://127.0.0.1:11434/v1`

---

## Executive Summary

The modular blueprint architecture on `feat/modular-blueprint-architecture` has been substantially implemented at the module level: **all 14 analytical blueprints** exist, are bound to deterministic Python/SciPy/Statsmodels/Scikit-learn functions, and pass unit-level numerical checks against reference libraries (`101 passed` in `pytest -v --ignore=tests/test_demo_data.py`).

However, **the end-to-end autonomous LLM pipeline is NOT working reliably in practice**:
- **Live Ollama (`qwen3.5:0.8b`) E2E Failure (0/10 blueprints executed):** Across all 10 audit questions run with `use_llm=True`, `qwen3.5:0.8b` returned `"decision": "request_information"` (9 cases) or `"decision": "abstain"` (1 case) with `"blueprint_id": null` (8 cases) or mismatched `blueprint_id` + `"request_information"` (2 cases). Because `validate_plan_against_whitelist()` accepts any `"request_information"` or `"abstain"` response without requiring a clarification question or checking `blueprint_id`, the workflow skipped execution (`analyses = []`) and returned `"Unable to complete analysis ... due to data or prerequisite constraints."` for **all 10 questions**.
- **Deterministic Fallback Routing Gaps:** With `use_llm=False`, `_deterministic_plan()` has no handler for `quality` or `datetime`/trend analysis, misroutes `"Compare <num1> and <num2>"` to `group_comparison`, misroutes categorical association (`chi_square_independence`) to `correlation_matrix` whenever ≥2 numeric columns exist, and never abstains on unanswerable or ambiguous questions.
- **Disconnected & Unwired Subsystems:** `visualization` (`select_chart_type`, `generate_plot`), `ArtifactManager`, `persist_history`, `large_file_threshold_bytes`/`chunk_size_rows`, and `max_retries_per_step` are not wired into `AnalyticalSession.ask()` or `AnalyticalSession.load()`.
- **Unhandled Edge-Case Exceptions:** 3 of 9 failure-safety edge cases raised unhandled Python exceptions (`ValueError` in `compute_empirical_probability` for non-numeric threshold; `KeyError` in `run_linear_regression` when `predictor_cols` is a string; `ValueError` in `run_linear_regression` when `target_col` is included in `predictor_cols`).

---

## 1. Subsystem Verification Matrix

| Subsystem | Status | Key Evidence & Gaps |
| :--- | :--- | :--- |
| **CSV ingestion** | **VERIFIED** | `src/ai_csv_data_analyst/ingestion/csv_loader.py` (`ingest_csv`), `delimiter_detector.py`, `encoding_detector.py`, `ingestion_validator.py`. Handles BOM, delimiter sniffing, encoding fallback, 0-byte/header-only files, and SHA-256 `dataset_id`. Note: `AnalyticalSession.load()` does not pass `ExecutionConfig.sample_rows_for_large_files` or `chunk_size_rows` to `ingest_csv()`. |
| **Dataset profiling** | **VERIFIED** | `src/ai_csv_data_analyst/profiling/dataset_profiler.py` (`profile_dataset`, `build_compact_profile`), `datetime_detector.py`, `identifier_detector.py`. Produces `DatasetProfile` and token-compact `CompactDatasetProfile`. |
| **Semantic classification** | **VERIFIED** | `src/ai_csv_data_analyst/profiling/semantic_classifier.py` (`classify_semantic_type`). Classifies `CONSTANT`, `BOOLEAN`, `DATETIME`, `URL`, `NUMERIC_IDENTIFIER`, `BINARY`, `ORDINAL`, `NUMERIC_MEASUREMENT`, `CATEGORICAL`, `FREE_TEXT`, `UNKNOWN`. |
| **Data-quality assessment** | **VERIFIED** | `src/ai_csv_data_analyst/quality/quality_scorer.py` (`assess_data_quality`), `missing_value_analyzer.py`, `duplicate_detector.py`, `invalid_value_detector.py`. Separates `DATA_ERROR`, `DATA_WARNING`, `SUSPICIOUS_OBSERVATION`, and `STATISTICAL_ANOMALY` (outliers do not penalize integrity score). |
| **Statistical analysis** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/statistics/` (`descriptive_statistics.py`, `distribution_analysis.py`, `correlation_analysis.py`, `frequency_analysis.py`, `statistical_validation.py`). Numerically accurate vs NumPy/SciPy, but `compute_correlation_matrix` / `extract_clean_numeric` edge cases and `ProfilingConfig` propagation from `AnalyticalSession` are incomplete. |
| **Analytical methods** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/analytics/` (`hypothesis_testing.py`, `group_comparison.py`, `association_analysis.py`, `outlier_analysis.py`, `probability_analysis.py`, `regression_analysis.py`). Core math matches SciPy/Statsmodels, but 3 unhandled exceptions remain (`compute_empirical_probability` non-numeric `>`, `run_linear_regression` string `predictor_cols` and `target_col` in `predictor_cols`), `one_sample_t_test` on constant data returns `status=success` with `NaN`, and `compute_distribution_probability` is unexposed by any blueprint. |
| **Blueprint registration & matching** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/blueprints/blueprint_registry.py` (14 blueprints), `blueprint_matcher.py` (`match_blueprints`), `blueprint_validator.py`. All 14 blueprints are registered and callable, but `validate_blueprint_parameters()` does not validate `column_list` types, and `validate_blueprint_applicability()` checks `min_sample_size` against total `profile.row_count` rather than non-missing count. |
| **Local LLM integration** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/intelligence/llm_client.py` (`LLMClient`). Connects to live Ollama `qwen3.5:0.8b`, measures tokens and latency, and enforces timeouts/retries. However, `qwen3.5:0.8b` fails blueprint selection in 10/10 E2E queries (returning `request_information`/`abstain`). Response generation (`generate_response`) works when given valid `AnalysisResult`s. |
| **Context construction** | **VERIFIED** | `src/ai_csv_data_analyst/intelligence/context_builder.py` (`ContextBuilder`, `estimate_tokens`). Builds Level 1–3 compact JSON without sending raw CSV rows and trims `histogram` arrays when exceeding `token_budget`. |
| **Analytical planning** | **FAILED** | `src/ai_csv_data_analyst/intelligence/analytical_planner.py` (`plan_analysis`, `_deterministic_plan`), `question_interpreter.py`, `structured_output_parser.py`. Live SLM planning failed to execute any blueprint on 10/10 queries; deterministic fallback lacks `quality` and `datetime` trend routes, misroutes 2-numeric comparison and categorical association, and never abstains when columns exist. |
| **Workflow orchestration** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/orchestration/workflow_engine.py` (`AnalyticalSession`), `execution_manager.py` (`execute_blueprint`). Executes and caches blueprints cleanly when planned, but ignores `ExecutionConfig.max_retries_per_step`, `large_file_threshold_bytes`, `chunk_size_rows`, `artifact_dir`, and `CacheConfig.persist_history`. |
| **Result validation** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/orchestration/result_validator.py` (`validate_analysis_result`). Catches non-finite top-level floats and out-of-bounds `p_value`/`f_p_value`/`probability`, but does not recurse into nested dicts (e.g., `normality_test.p_value`, `coefficients.*.p_value`) and leaves `result.status == ExecutionStatus.SUCCESS` even when `validation.status == ValidationStatus.INVALID`. |
| **Caching** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/memory/dataset_cache.py`, `result_cache.py`, `execution_history.py`. LRU caching works for identical calls, but cache keys omit `ProfilingConfig` (e.g. `missing_tokens`, `strict_mode`, `delimiter`) and `ExecutionHistory` persistence (`persist_history`) is unimplemented. |
| **Visualization** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/visualization/chart_selector.py`, `plot_generator.py`. Works standalone for `histogram`, `bar`, `scatter`, `box`, but: (1) **not integrated** into `AnalyticalSession.ask()` or `report_builder.py`; (2) `plot_generator.py` has **no `line` branch** even though `select_chart_type()` returns `"line"` for datetime+numeric; (3) `box` ignores `col_y` (cannot plot grouped boxplots). |
| **Reporting** | **PARTIALLY VERIFIED** | `src/ai_csv_data_analyst/reporting/report_builder.py` (`build_analysis_report`), `interfaces/cli.py`, `interfaces/api.py`, `app.py`. Produces structured JSON/CLI output, but `app.py` `--ask` drops `--encoding`, `--strict`, `--missing-tokens`, and `--col-missing-tokens` flags, and reports omit `clarification_message` and `plan.rationale`. |

---

## 2. Verification of All 14 Registered Blueprints

Tested via `execute_blueprint()`, `validate_blueprint_parameters()`, and `validate_blueprint_applicability()` on a synthetic 40-row dataset (`/tmp/audit_synthetic.csv`) containing numeric (`num_x`, `num_y`, `before`, `after`), categorical (`cat_a`, `cat_b`), identifier (`id`), constant (`const_col`), all-missing (`all_missing`), and small-sample (`small_num`, $n=2$) columns.

| # | `blueprint_id` | Execution Function | Callable | Valid Run Status | Validation Status | Missing Param Rejected | Bad Role Rejected | Overall Status |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `descriptive_stats_numeric` | `compute_descriptive_statistics` | Yes | `success` | `valid` | Yes | Yes | **VERIFIED** |
| 2 | `categorical_frequency` | `compute_frequency_analysis` | Yes | `success` | `valid` | Yes | Yes | **VERIFIED** |
| 3 | `distribution_analysis` | `analyze_distribution` | Yes | `success` | `valid` | Yes | Yes | **VERIFIED** |
| 4 | `outlier_detection` | `detect_outliers` | Yes | `success` | `valid` | Yes | Yes | **VERIFIED** |
| 5 | `bivariate_correlation` | `compute_correlation` | Yes | `success` | `valid` | Yes | Yes | **VERIFIED** |
| 6 | `correlation_matrix` | `compute_correlation_matrix` | Yes | `success` | `valid` | Yes | Yes | **PARTIALLY VERIFIED** (`column_list` type not validated) |
| 7 | `group_comparison` | `compare_groups` | Yes | `success` | `valid` | Yes | Yes | **VERIFIED** |
| 8 | `one_sample_t_test` | `run_one_sample_t_test` | Yes | `success` | `valid` | Yes | Yes | **PARTIALLY VERIFIED** (constant col yields `status=success` with `NaN` `t_statistic`/`p_value`) |
| 9 | `paired_t_test` | `run_paired_t_test` | Yes | `success` | `valid` | Yes | Yes | **VERIFIED** |
| 10 | `chi_square_independence` | `analyze_crosstab` | Yes | `success` | `valid` | Yes | Yes | **VERIFIED** |
| 11 | `linear_regression` | `run_linear_regression` | Yes | `success` | `valid` | Yes | Yes | **PARTIALLY VERIFIED** (unhandled `KeyError`/`ValueError` on `str` predictors or `target_col` in `predictor_cols`) |
| 12 | `logistic_regression` | `run_logistic_regression` | Yes | `success` | `valid` | Yes | Yes | **PARTIALLY VERIFIED** (does not respect `ProfilingConfig` missing tokens in target; `target_col` in `predictor_cols` unchecked) |
| 13 | `empirical_probability` | `compute_empirical_probability` | Yes | `success` | `valid` | Yes | N/A (`any`) | **PARTIALLY VERIFIED** (unhandled `ValueError` on non-numeric `value` with `>`/`<` operator; `==`/`!=` ignores `ProfilingConfig` missing tokens) |
| 14 | `conditional_probability` | `compute_conditional_probability` | Yes | `success` | `valid` | Yes | N/A (`any`) | **PARTIALLY VERIFIED** (ignores `ProfilingConfig` missing tokens) |

### Edge-Case & Failure-Safety Test Results

| Test Case | Observed Outcome | Safe Failure? |
| :--- | :--- | :---: |
| `empirical_probability` (`operator=">"`, `value="not_a_number"`) | **Unhandled `ValueError: could not convert string to float: 'not_a_number'`** | **No** |
| `linear_regression` (`predictor_cols="num_x"` as `str` instead of `list`) | **Unhandled `KeyError: "Predictor column 'n' not found."`** | **No** |
| `linear_regression` (`target_col="num_y"` inside `predictor_cols=["num_y", "num_x"]`) | **Unhandled `ValueError: All arrays must be of the same length`** | **No** |
| `one_sample_t_test` on `const_col` (`popmean=5.0`) | `status=success`, `validation=invalid`, `errors=[]`, `t_statistic=nan`, `p_value=nan` | **No** (status should be `failed`) |
| `descriptive_stats_numeric` on `const_col` | `status=success`, `validation=valid_with_warnings`, `warnings=['Column is constant...']` | **Yes** |
| `bivariate_correlation` on `const_col` | `status=failed`, `validation=invalid`, `errors=['One or both columns are constant...']` | **Yes** |
| `descriptive_stats_numeric` on `all_missing` | `status=failed`, `validation=not_applicable`, `errors=["Column 'all_missing' is completely empty."]` | **Yes** |
| `distribution_analysis` on `small_num` ($n=2$) | `status=failed`, `validation=invalid`, `errors=['At least 8 valid observations are required...']` | **Yes** |

---

## 3. Complete End-to-End Pipeline Verification (10 Question Types)

Tested on three datasets:
- `demo_data/sales_data.csv` ($1000 \times 14$, quality score `100.0`)
- `demo_data/boston.csv` ($506 \times 14$, quality score `100.0`)
- `demo_data/Month_Value_1.csv` ($96 \times 5$, quality score `82.67`)

| # | Question Type | Dataset & Prompt | Live LLM (`use_llm=True`) | Deterministic (`use_llm=False`) | Classification |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | Explain my dataset | `sales_data.csv`: *"Explain my dataset."* | `decision="abstain"`, `analyses=[]` | `descriptive_stats_numeric(Sales_Amount)` | **PARTIALLY VERIFIED** |
| 2 | Identify data-quality problems | `sales_data.csv`: *"Identify data-quality problems."* | `decision="request_information"`, `analyses=[]` | `descriptive_stats_numeric(Sales_Amount)` (ignores `quality_report`) | **FAILED** |
| 3 | Compare two numerical variables | `sales_data.csv`: *"Compare Sales_Amount and Unit_Price."* | `decision="request_information"`, `analyses=[]` | `group_comparison(Sales_Amount, Sales_Rep)` (wrong method) | **FAILED** |
| 4 | Identify unusual observations | `boston.csv`: *"Identify unusual observations in CRIM."* | `decision="request_information"`, `analyses=[]` | `descriptive_stats_numeric(CRIM)` (keyword `"unusual"` missed) | **FAILED** |
| 5 | Compare average values across categories | `sales_data.csv`: *"Compare average Sales_Amount across Region."* | `decision="request_information"`, `analyses=[]` | `group_comparison(Sales_Amount, Region)` (`one_way_anova`, `valid`) | **PARTIALLY VERIFIED** (works deterministic only) |
| 6 | Determine whether two categorical variables are associated | `sales_data.csv`: *"Determine whether Product_Category and Sales_Channel are associated."* | `decision="request_information"`, `analyses=[]` | `correlation_matrix` on numeric cols (never reaches `chi_square_independence`) | **FAILED** |
| 7 | Identify factors related to a target variable | `boston.csv`: *"Identify factors related to MEDV."* | `decision="request_information"`, `analyses=[]` | `correlation_matrix` on first 8 numeric cols (`valid`) | **PARTIALLY VERIFIED** (works deterministic only; omits `MEDV` if >8 numeric cols) |
| 8 | Analyse trends when datetime data is available | `Month_Value_1.csv`: *"Analyse Revenue trends over Period."* | `decision="request_information"`, `analyses=[]` | `descriptive_stats_numeric(Revenue)` (no time-series blueprint exists) | **NOT IMPLEMENTED** |
| 9 | Answer an ambiguous analytical question | `sales_data.csv`: *"What is interesting here?"* | `decision="request_information"`, `analyses=[]` (no clarification surfaced) | `descriptive_stats_numeric(Sales_Amount)` (does not ask for clarification) | **FAILED** |
| 10 | Handle an unanswerable question | `boston.csv`: *"What is the customer's favorite color and blood type?"* | `decision="request_information"`, `analyses=[]` | `descriptive_stats_numeric(CRIM)` (does not abstain) | **FAILED** |

---

## 4. Live Local LLM Verification (`qwen3.5:0.8b` via Ollama)

- **Ollama Server:** `http://127.0.0.1:11434/v1` — Reachable (`check_health() == True`)
- **Discovered Models:** `['qwen3.5:0.8b']` (`is_model_available() == True`)
- **Live Inference:** Executed 20 live `chat_json` calls across the 10 E2E questions plus 1 standalone `generate_response()` call.

### Recorded Live Inference Metrics & All 10 Payloads

| Case | Total Time (ms) | Tokens (Prompt / Comp / Total) | Call 1 (Interpretation) Latency & Parsed Output | Call 2 (Blueprint Selection) Latency & Raw Output (Decision / Blueprint / Params) | Validation & Final Explanation |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **1. Explain my dataset** | `45,090.0` (cold load) | `936 / 211 / 1,147` | `44,180.1 ms` — `intent="distribution"`, `target_columns=[all 14 cols]` | `908.0 ms` — `decision="abstain"`, `blueprint_id=null`, `parameters={}`, `confidence=0` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **2. Data-quality problems** | `1,218.4` | `950 / 183 / 1,133` | `573.0 ms` — `intent="distribution"`, `target_columns=[all 14 cols]` | `644.7 ms` — `decision="request_information"`, `blueprint_id=null`, `parameters={"method":"iqr"}`, `confidence=0.95` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **3. Compare two numerical** | `1,578.0` | `978 / 221 / 1,199` | `390.0 ms` — `intent="distribution"`, `target_columns=["Product_ID","Sale_Date","Sales_Amount","Quantity_Sold","Unit_Price"]` | `1,187.3 ms` — `decision="request_information"`, `blueprint_id=null`, `parameters={"value_col":"Sales_Amount","group_col":"Region"}`, `confidence=0.95` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **4. Unusual observations** | `1,266.3` | `919 / 189 / 1,108` | `470.9 ms` — `intent="distribution"`, `target_columns=[all 14 cols]` | `794.2 ms` — `decision="request_information"`, `blueprint_id=null`, `parameters={"column":"CRIM"}`, `confidence=0.85` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **5. Compare categories** | `1,110.6` | `964 / 146 / 1,110` | `277.3 ms` — `intent="distribution"`, `target_columns=["Region"]` | `832.6 ms` — `decision="request_information"`, `blueprint_id=null`, `parameters={"columns":["Region_and_Sales_Rep"]}`, `confidence=0` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **6. Categorical association** | `1,306.6` | `988 / 169 / 1,157` | `306.8 ms` — `intent="correlation"`, `target_columns=["Product_Category","Sales_Channel"]` | `999.1 ms` — `decision="request_information"`, `blueprint_id=null`, `parameters={"col_x":"Product_Category","col_y":"Sales_Channel"}`, `confidence=0.85` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **7. Factors related to target** | `1,154.5` | `892 / 162 / 1,054` | `268.7 ms` — `intent="distribution"`, `target_columns=["MEDV"]` | `885.1 ms` — `decision="request_information"`, `blueprint_id=null`, `parameters={"method":"pearson"}`, `confidence=0.95` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **8. Datetime trends** | `1,336.3` | `843 / 186 / 1,029` | `279.8 ms` — `intent="distribution"`, `target_columns=["Revenue"]` | `1,055.4 ms` — `decision="request_information"`, `blueprint_id="bivariate_correlation"`, `parameters={"col_x":"Revenue","col_y":"Sales_quantity"}`, `confidence=0.85` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **9. Ambiguous question** | `1,635.9` | `940 / 252 / 1,192` | `556.2 ms` — `intent="distribution"`, `target_columns=[all 14 cols]` | `1,078.9 ms` — `decision="request_information"`, `blueprint_id=null`, `parameters={"columns":["Product_ID","Sale_Date"],"method":"pearson"}`, `confidence=0.95` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |
| **10. Unanswerable question** | `1,278.3` | `928 / 195 / 1,123` | `492.7 ms` — `intent="distribution"`, `target_columns=[all 14 cols]` | `784.7 ms` — `decision="request_information"`, `blueprint_id="paired_t_test"`, `parameters={"col_before":null,"col_after":null,"alpha":0.05}`, `confidence=0` | `analyses=[]`; Deterministic: *"Unable to complete analysis..."* |

**Standalone Call 3 (`generate_response`) Test** (with `descriptive_stats_numeric` on `Sales_Amount`, `n=1000`):
- **Inference Time:** `1,562.4 ms`
- **Parsed Output (`source="slm"`):**
  - `summary`: `"The average Sales_Amount is 5019.27, with a standard deviation of 2846.79 and a sample size of 1000."`
  - `key_findings`: `["Average Sales_Amount: 5019.27", "Standard Deviation: 2846.79", "Sample Size: 1000"]`
  - Accurately grounded in the deterministic `AnalysisResult` without hallucinated numbers.

**Assessment:** Ollama connectivity and `generate_response()` are **VERIFIED**, but live SLM-driven `plan_analysis()` with `qwen3.5:0.8b` is **FAILED** due to prompt/schema misalignment (`qwen3.5:0.8b` consistently emits `request_information` with `blueprint_id: null` instead of selecting a blueprint).

---

## 5. Numerical Correctness Verification

Compared against `numpy`, `scipy.stats`, `statsmodels.api`, `sklearn`, and `pandas.crosstab` on `/tmp/audit_synthetic.csv` ($n=40$), `/tmp/audit_dirty.csv` ($n=8$ with `NA`, `bad_str`, `inf`), and `tests/unit/test_statistics_and_analytics.py`:

| Procedure | Reference Library | Max Observed Delta | Status |
| :--- | :--- | :---: | :--- |
| `descriptive_stats_numeric` | `numpy.mean`, `median`, `std(ddof=1)`, `scipy.stats.skew(bias=False)`, `kurtosis(fisher=True, bias=False)` | `< 1e-5` | **VERIFIED** |
| `categorical_frequency` | `pandas.Series.value_counts` / cardinality | Exact match (`cardinality=4`) | **VERIFIED** |
| `distribution_analysis` | `scipy.stats.shapiro` | `< 1e-5` | **VERIFIED** |
| `outlier_detection` (IQR) | `numpy.quantile(method="linear")` + `1.5*IQR` | Exact match (`count=1`) | **VERIFIED** |
| `bivariate_correlation` (Pearson) | `scipy.stats.pearsonr` | `< 1e-5` | **VERIFIED** |
| `correlation_matrix` | `scipy.stats.pearsonr` | `< 1e-5` | **VERIFIED** |
| `group_comparison` (4 groups) | `scipy.stats.f_oneway` & `scipy.stats.kruskal` | `< 1e-5` | **VERIFIED** |
| `one_sample_t_test` | `scipy.stats.ttest_1samp` | `< 1e-5` | **VERIFIED** (except constant column → `NaN` with `status=success`) |
| `paired_t_test` | `scipy.stats.ttest_rel` | `< 1e-5` | **VERIFIED** |
| `chi_square_independence` | `scipy.stats.chi2_contingency(pd.crosstab(...))` | `< 1e-5` | **VERIFIED** |
| `linear_regression` | `statsmodels.api.OLS` | `< 1e-5` | **VERIFIED** |
| `logistic_regression` | `sklearn.linear_model.LogisticRegression`, `accuracy_score`, `roc_auc_score` | `< 1e-5` | **VERIFIED** |
| `empirical_probability` | Exact empirical proportion | `< 1e-5` | **VERIFIED** |
| `conditional_probability` | Exact conditional proportion | `< 1e-5` | **VERIFIED** |
| Dirty-data handling (`audit_dirty.csv`) | `NA`, `bad_str`, `inf` in numeric col (5/7 valid = 71.4%) | Profiler classifies as `string/category`; blueprint gate safely rejects (`FAILED`), while direct `compute_descriptive_statistics()` yields `n=5, mean=30.0` | **VERIFIED** |
| Automated unit suite (`pytest`) | `tests/unit/test_statistics_and_analytics.py` | All assertions passed | **VERIFIED** |

---

## 6. Architectural Weaknesses & Recommended Fixes

1. **Cache Invalidation (`dataset_cache.py`, `result_cache.py`):**
   - *Issue:* `DatasetCache` keys only by `dataset_id` (file SHA-256) and `ResultCache` keys by `(dataset_id, blueprint_id, version, resolved_params)`. Both omit `ProfilingConfig` (`missing_tokens`, `strict_mode`, `delimiter`), so reloading the same file with different missing tokens in a session returns stale cached profiles/results.
   - *Fix:* Include a hash of `ProfilingConfig` in both cache keys.

2. **Data Leakage (`regression_analysis.py`):**
   - *Issue:* `_check_leakage_risk()` only emits a heuristic warning when `target` contains `"total"|"sum"|"net"` and predictors contain `"subtotal"|"tax"|"discount"|...`. Crucially, `run_linear_regression()` and `run_logistic_regression()` do **not** block `target_col` from appearing in `predictor_cols` (causing an unhandled `ValueError` in OLS or trivial 100% accuracy in logistic regression).
   - *Fix:* Explicitly reject `target_col in predictor_cols` and evaluate full-model metrics on train/test or cross-validated splits when sample size allows.

3. **Invalid Blueprint Selection (`analytical_planner.py`, `structured_output_parser.py`, `prompt_manager.py`):**
   - *Issue:* `qwen3.5:0.8b` frequently outputs `"decision": "request_information"` with `"blueprint_id": null` even for clear queries, and `validate_plan_against_whitelist()` accepts it, bypassing both blueprint execution and deterministic fallback. In deterministic mode, `_deterministic_plan()` misroutes 2-numeric comparisons to `group_comparison` and categorical association to `correlation_matrix`.
   - *Fix:* Require `clarification_question` when `decision == "request_information"`, fall back to `_deterministic_plan()` when SLM returns `request_information` without a clarification question, check `len(target_cats) >= 2` before `len(num_cols) >= 2`, and add a few-shot JSON example in `BLUEPRINT_SELECTION_SYSTEM`.

4. **Model Hallucinations (`question_interpreter.py`, `analytical_planner.py`):**
   - *Issue:* In Case 9 (*"What is interesting here?"*), `qwen3.5:0.8b` proposed `Product_ID` (an identifier) and `Sale_Date` (a datetime) for a `pearson` correlation matrix; in Case 5, it claimed `'Region_and_Sales_Rep'` was a numeric comparison problem; in Case 10, it proposed `paired_t_test` with `null` columns while its rationale discussed `categorical_frequency`. Whitelist guards blocked invalid columns/blueprints, preventing unsafe execution.
   - *Fix:* Filter out `IDENTIFIER` and `DATETIME` columns in `validate_plan_against_whitelist()` when a blueprint requires `numeric`.

5. **Unsupported Operations (`blueprint_registry.py`, `plot_generator.py`):**
   - *Issue:* No datetime / time-series trend blueprint exists (`Month_Value_1.csv` trend queries cannot be answered); `compute_distribution_probability` in `probability_analysis.py` has no registered blueprint; `plot_generator.py` has no `line` chart branch despite `chart_selector.py` returning `"line"`.
   - *Fix:* Add a `time_series_trend` blueprint and implement the `line` and grouped `box` branches in `plot_generator.py`.

6. **Incorrect Assumptions (`blueprint_validator.py`, `probability_analysis.py`, `regression_analysis.py`):**
   - *Issue:* `validate_blueprint_applicability()` checks `min_sample_size` against `profile.row_count` (total rows) rather than non-missing valid rows. `compute_empirical_probability` (`==`/`!=`), `compute_conditional_probability`, and `run_logistic_regression` use `.dropna()` without consulting `ProfilingConfig.is_missing_token()`, treating `"NA"`/`"null"` as valid categories.
   - *Fix:* Check `cprof.valid_count >= spec.min_sample_size` and apply `ProfilingConfig.is_missing_token()` consistently across all categorical/probability functions.

7. **Unsafe Execution Paths (`blueprint_validator.py`, `regression_analysis.py`, `probability_analysis.py`, `hypothesis_testing.py`):**
   - *Issue:* `validate_blueprint_parameters()` does not validate `param_type == "column_list"` (allowing `str` to iterate character-by-character); `compute_empirical_probability` crashes on non-numeric `value` with `>`/`<`; `run_one_sample_t_test` returns `status=success` with `NaN` on constant columns.
   - *Fix:* Enforce `isinstance(val, list)` for `column_list`, wrap `float(value)` with safe `ExecutionStatus.FAILED` return, and fail early on `sd == 0` in `run_one_sample_t_test()`.

8. **Unnecessary Context Consumption (`question_interpreter.py`, `analytical_planner.py`):**
   - *Issue:* Every `ask()` call sends `{column: extended_type}` for all columns in Call 1, then sends `dataset_overview` + 5 compact blueprint specs (~750 prompt tokens) in Call 2, and `qwen3.5:0.8b` still returns `request_information` (~1,100–1,200 total tokens wasted per failed query).
   - *Fix:* Skip Call 1 when deterministic column/intent matching has high confidence, or combine interpretation + selection into a single compact SLM call for small models.

9. **Redundant Computation (`workflow_engine.py`, `regression_analysis.py`):**
   - *Issue:* `AnalyticalSession.load()` calls `ingest_csv()` (which runs `load_csv()` + full structural diagnostics) and then on cache miss calls `profile_csv()` (which calls `load_csv()` a **second time** on the same file). Additionally, `run_linear_regression()` and `run_logistic_regression()` slice `df.iloc[[idx]]` cell-by-cell in Python loops ($O(N \times k)$).
   - *Fix:* Reuse `ing.loaded_csv` in `profile_csv()` and vectorize/single-pass column parsing in regression.

10. **Error Recovery (`workflow_engine.py`, `result_validator.py`, `app.py`):**
    - *Issue:* `ExecutionConfig.max_retries_per_step` and `allow_llm_fallback_to_deterministic` are unused in `workflow_engine.py`; `validate_analysis_result()` does not inspect nested `p_value` fields or downgrade `result.status` to `FAILED` when `ValidationStatus.INVALID`; `app.py --ask` drops `--encoding`, `--strict`, and `--missing-tokens`.
    - *Fix:* Wire `ExecutionConfig` retry/fallback controls into `AnalyticalSession`, recursively validate nested `p_value`/float fields in `result_validator.py`, and forward all CLI flags in `app.py`.

---

## 7. Reproduction Commands

```bash
# 1. Existing unit/integration suite (excluding slow multi-GB demo_data scan)
pytest -v --ignore=tests/test_demo_data.py

# 2. Live Ollama + Qwen 3.5 0.8B E2E check
ollama serve &
python3 -m ai_csv_data_analyst demo_data/sales_data.csv --ask "Compare average Sales_Amount across Region." --json
```

*Note: No repository source files were modified during this audit; only `POST_MIGRATION_AUDIT.md` was created.*


---

## 8. Milestone 9: Repair & Validation Results (Post-Fix)

### 8.1 Previously Identified Issues Fixed

1. **Analytical Planner & Decision Engine (`intelligence/`):**
   - `prompt_manager.py`: Added explicit intent taxonomy and a concrete JSON example for `BLUEPRINT_SELECTION_SYSTEM`.
   - `question_interpreter.py`: Implemented 16 canonical intents (`dataset_understanding`, `descriptive_statistics`, `data_quality`, `frequency_analysis`, `distribution_analysis`, `outlier_detection`, `correlation`, `categorical_association`, `group_comparison`, `hypothesis_testing`, `probability`, `regression`, `time_series_analysis`, `visualization`, `ambiguous`, `unsupported`) with semantic-role-aware routing and guards against 0.8B SLM intent downgrading.
   - `structured_output_parser.py`: Enforced that `request_information` must have a non-empty `clarification_question` and `blueprint_id=null`; `abstain` must have a `rationale`; `recommend_analysis` validates `column_list` types and semantic role compatibility.
   - `analytical_planner.py`: Added deterministic handlers for `data_quality`, `dataset_understanding`, `time_series_analysis`, `categorical_association`, `frequency_analysis`, `hypothesis_testing`, `probability`, `visualization`, `ambiguous`, and `unsupported`; added deterministic fallback recovery when SLM returns empty `request_information` or misaligned blueprints.
2. **Blueprint, Result, Regression & Probability Safety (`blueprints/`, `orchestration/`, `analytics/`):**
   - `blueprint_validator.py`: Validated `column_list` types, non-missing `valid_count >= min_sample_size`, finite numeric/alpha bounds, `dict` parameter types, and target-leakage rejection (`target_col in predictor_cols`).
   - `execution_manager.py`: Caught `ValidationError` and execution exceptions into structured `AnalysisResult(status=FAILED)`; propagated `ProfilingConfig` and `max_retries`.
   - `result_validator.py`: Added recursive validation of nested `p_value`, `f_p_value`, `probability`, `roc_auc`, `NaN`/`Inf`, and confidence intervals; downgraded `result.status` to `ExecutionStatus.FAILED` when `ValidationStatus.INVALID`.
   - `response_generator.py`: Filtered out `FAILED`/`INVALID` results before LLM explanation; surfaced `clarification_message`, `abstention_reason`, and `quality_report` findings.
   - `regression_analysis.py`: Vectorized/single-pass numeric parsing (eliminated $O(N \times k)$ `df.iloc[[idx]]` loop), blocked `target_col in predictor_cols` and string `predictor_cols`, respected `ProfilingConfig` missing tokens in logistic regression.
   - `probability_analysis.py`: Returned structured `FAILED` results on non-numeric thresholds or invalid distribution parameters; respected `ProfilingConfig` missing tokens in `==`/`!=` and conditional probability.
   - `hypothesis_testing.py`: Returned structured `FAILED` result on zero-variance constant columns in `run_one_sample_t_test`.
3. **Disconnected Components & New Capabilities (`orchestration/`, `visualization/`, `memory/`, `reporting/`, `app.py`):**
   - `profiler.py` + `workflow_engine.py`: Passed `loaded_csv` from `ingest_csv()` to `profile_csv()` so CSV files are read **once**; wired `ArtifactManager`, `ExecutionHistory` persistence (`persist_history`), `ExecutionConfig` (`large_file_threshold_bytes`, `chunk_size_rows`, `sample_rows_for_large_files`, `max_retries_per_step`, `allow_llm_fallback_to_deterministic`), and `DatasetCache.make_key()` with `ProfilingConfig` hashing.
   - `visualization/plot_generator.py` + `workflow_engine.py` + `report_builder.py`: Implemented `line` charts and grouped `box` plots; integrated chart generation into `AnalyticalSession.ask()` and `build_analysis_report()`.
   - `app.py` + `interfaces/cli.py`: Forwarded `--strict`, `--encoding`, `--missing-tokens`, and `--col-missing-tokens` to `run_ask_command()`.
   - `analytics/time_series_analysis.py` + `blueprint_registry.py`: Added `time_series_trend` and `distribution_probability` blueprints (16 total registered blueprints).

### 8.2 Regression Test Results

- `pytest -q --ignore=tests/test_demo_data.py`: **105 passed, 0 failed** (18.43s), including 4 new tests in `tests/unit/test_milestone9_repairs.py`.

### 8.3 Live Qwen 3.5 0.8B Evaluation (10 Original Cases — Combined Mode)

| Case | Decision (Source) | Executed Blueprint(s) | Validation | Viz | Tokens | Time (ms) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| 1. Explain my dataset | `recommend_analysis` (`deterministic`) | `descriptive_stats_numeric`, `categorical_frequency` | `valid`, `valid` | 2 | 2,566 | 4,400 |
| 2. Data-quality problems | `recommend_analysis` (`deterministic`) | `outlier_detection` (+ quality summary) | `valid` | 1 | 1,783 | 2,124 |
| 3. Compare two numerical | `recommend_analysis` (`deterministic`) | `bivariate_correlation` | `valid` | 1 | 2,021 | 3,755 |
| 4. Unusual observations | `recommend_analysis` (`deterministic`) | `outlier_detection` | `valid` | 1 | 2,053 | 3,599 |
| 5. Compare categories | `recommend_analysis` (`slm`) | `group_comparison` | `valid` | 1 | 2,047 | 2,885 |
| 6. Categorical association | `recommend_analysis` (`deterministic`) | `chi_square_independence` | `valid` | 0 | 1,981 | 3,130 |
| 7. Factors related to target | `recommend_analysis` (`slm`) | `bivariate_correlation` | `valid` | 1 | 1,661 | 1,951 |
| 8. Datetime trends (`Month_Value_1.csv`) | `abstain` (`deterministic`) | `[]` (ambiguous `DD.MM.YYYY` dates withheld by profiler) | N/A | 0 | 1,101 | 534 |
| 9. Ambiguous question | `request_information` (`deterministic`) | `[]` (clarification returned) | N/A | 0 | 357 | 565 |
| 10. Unanswerable question | `abstain` (`deterministic`) | `[]` (abstention returned) | N/A | 0 | 345 | 497 |

*Note on Case 8:* `Month_Value_1.csv` uses ambiguous `DD.MM.YYYY` dates (`01.01.2015`, `01.02.2015`), which the profiler intentionally withholds from `datetime_candidates`; `time_series_trend` executes and generates a `line` chart on datasets with unambiguous ISO dates (e.g., `sales_data.csv` `Sale_Date` and `tests/unit/test_milestone9_repairs.py`).

### 8.4 50-Question Benchmark Measurements

Evaluated across `sales_data.csv`, `boston.csv`, and `Month_Value_1.csv` (50 questions spanning 12 categories):

| Mode | Intent Acc | Col Acc | Blueprint Acc | Param Acc | Clarification Acc | Abstention Acc | Exec Success | Result Valid | Total Tokens | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deterministic** | `1.000` | `1.000` | `0.960` | `0.960` | `1.000` | `1.000` | `1.000` | `1.000` | `0` | `4.3` |
| **Live SLM Only (`qwen3.5:0.8b`)** | `0.780` | `1.000` | `0.400` | `0.400` | `1.000` | `1.000` | `0.933` | `0.933` | `61,662` | `1,209.3` |
| **Combined (SLM + Fallback)** | `0.780` | `1.000` | `0.900` | `0.860` | `1.000` | `1.000` | `1.000` | `1.000` | `60,685` | `1,097.7` |

### 8.5 Issues Remaining

- **0.8B SLM Standalone Blueprint Accuracy (`0.400`):** Without deterministic fallback, `qwen3.5:0.8b` still struggles with multi-parameter blueprint selection (`0.400` blueprint/param accuracy), making the **Combined** architecture essential for reliable autonomous execution (`0.900` blueprint accuracy, `1.000` execution success and result validity).
- **Ambiguous Date Formats (`Month_Value_1.csv`):** `DD.MM.YYYY` dates without explicit format hints are withheld by the profiler's ambiguity guard, causing `time_series_analysis` to abstain on `Month_Value_1.csv` while succeeding on ISO-dated datasets (`sales_data.csv`).


---

## Milestone 10: Generalisation and Reliability Results

### 1. Original Architecture Limitations
- Milestone 9 evaluated only 50 questions across 3 datasets (`sales_data.csv`, `boston.csv`, `Month_Value_1.csv`) and invoked `qwen3.5:0.8b` unconditionally on every query (60,685 tokens for 50 questions), even when deterministic routing already had higher accuracy (96% vs 40% SLM-only).
- Dot-separated ambiguous dates (`01.02.2015` in `Month_Value_1.csv`) were not recognized by `parser.py`/`profiler.py` as potential datetime candidates, preventing a user-driven date-format clarification workflow.
- `csv_loader.py` failed with `TypeError` on CSVs containing duplicate column names (discovered on `demo_data/train_and_test2.csv`).
- Regression modules reported only in-sample OLS/logistic fit without held-out predictive evaluation (`train_test_split`, cross-validation, MAE/MSE/RMSE/R², precision/recall/F1/confusion matrix).

### 2. Changes Implemented
- **Selective SLM Invocation (`analytical_planner.py`, `workflow_engine.py`, `execution_context.py`, `core/config.py`):** Added `should_invoke_slm()` and `routing_mode` (`"selective"`, `"combined"`, `"slm_only"`, `"deterministic"`). Mode A bypasses the SLM when intent and required columns are explicitly grounded; Mode B invokes the SLM for unfamiliar/indirect phrasing; Mode C handles clarification and abstention deterministically. Recorded `slm_invoked` and `routing_reason` in `ExecutionContext`.
- **Date-Format Resolution Workflow (`config.py`, `parser.py`, `profiler.py`, `profiling_schemas.py`, `dataset_profiler.py`, `time_series_analysis.py`, `workflow_engine.py`):** Extended date parsing to `[./-]` separators and symmetric dates; added `per_column_date_formats` to `ProfilingConfig`; surfaced `ambiguous_datetime_candidates` in `CompactDatasetProfile`; added `AnalyticalSession.resolve_date_format(column, date_format)` to re-profile in-memory without disk re-reads and propagate the format to `time_series_trend`.
- **Regression Predictive Evaluation (`regression_analysis.py`):** Added reproducible `train_test_split(random_state=42)` + 5-fold `KFold` CV (`test_mae`, `test_mse`, `test_rmse`, `test_r_squared`, `cv_rmse_mean`, `cv_r_squared_mean`) for OLS when $n \ge 20$/$25$, and stratified held-out evaluation (`test_accuracy`, `test_precision`, `test_recall`, `test_f1`, `confusion_matrix`, `test_roc_auc`) for logistic regression, explicitly separated from in-sample explanatory fit.
- **Data-Quality Reporting & Ingestion Robustness (`response_generator.py`, `csv_loader.py`):** Separated `[Data Error - integrity]`, `[Data Warning]`, `[Suspicious Observation]`, and `[Statistical Anomaly - investigate, not automatic error]` in user-facing explanations; fixed `csv_loader.py` to iterate columns via `df.iloc[:, col_idx]` so duplicate column names do not crash ingestion.

### 3. Files Modified
- `src/ai_csv_data_analyst/config.py`
- `src/ai_csv_data_analyst/parser.py`
- `src/ai_csv_data_analyst/profiler.py`
- `src/ai_csv_data_analyst/profiling/profiling_schemas.py`
- `src/ai_csv_data_analyst/profiling/dataset_profiler.py`
- `src/ai_csv_data_analyst/ingestion/csv_loader.py`
- `src/ai_csv_data_analyst/core/config.py`
- `src/ai_csv_data_analyst/core/execution_context.py`
- `src/ai_csv_data_analyst/intelligence/analytical_planner.py`
- `src/ai_csv_data_analyst/intelligence/response_generator.py`
- `src/ai_csv_data_analyst/orchestration/workflow_engine.py`
- `src/ai_csv_data_analyst/analytics/time_series_analysis.py`
- `src/ai_csv_data_analyst/analytics/regression_analysis.py`
- `tests/unit/test_milestone10_generalisation.py` (new test file)

### 4. New Benchmark Design & Dataset Inventory (Version `1.0.0`)
200 analytical questions across **10 genuinely different datasets** (7 new datasets beyond the original 3):
1. `demo_data/sales_data.csv` ($1000 \times 14$): Retail sales, ISO `Sale_Date`, numeric + categorical (Dev)
2. `demo_data/boston.csv` ($506 \times 14$): All-numeric housing regression (Dev)
3. `demo_data/Month_Value_1.csv` ($96 \times 5$): Ambiguous `DD.MM.YYYY` dates + missing values (Dev)
4. `demo_data/WA_Fn-UseC_-Telco-Customer-Churn.csv` ($7043 \times 21$): Churn binary classification, high-cardinality ID (Val)
5. `demo_data/movies.csv` ($7668 \times 15$): Film metrics with missing values and skewed `gross`/`budget` (Val)
6. `/tmp/m10_datasets/synthetic_timeseries_paired.csv` ($50 \times 7$): Controlled ISO time-series + paired pre/post scores (Val)
7. `demo_data/netflix_titles.csv` ($8807 \times 12$): Media catalog with missing values & indirect phrasing (Held-out)
8. `demo_data/HDHI_Admission_data.csv` ($15757 \times 56$): Clinical admissions with identifiers, mixed/dirty values (Held-out)
9. `demo_data/train_and_test2.csv` ($1309 \times 28$): Titanic dataset with duplicate `zero` column names & constant columns (Held-out)
10. `/tmp/m10_datasets/synthetic_edge_dirty.csv` ($64 \times 6$): Controlled duplicate rows, `N/A`/`invalid_txt`, constant column, lognormal skew, 90/10 imbalanced tier, outlier `99999.0` (Held-out)

### 5. Question Inventory & Split Methodology
- **Splits:** Development (`n=60`, Dev datasets), Validation (`n=60`, Val datasets), Held-Out (`n=80`, unseen datasets + unseen indirect/conversational/terminology-varied phrasings). Held-out questions were not used to tune routing rules.
- **Categories (16):** `dataset_understanding` (10), `descriptive_statistics` (21), `data_quality` (14), `frequency_analysis` (18), `distribution_analysis` (13), `outlier_detection` (16), `correlation` (17), `categorical_association` (10), `group_comparison` (16), `regression` (13), `hypothesis_testing` (6), `time_series_analysis` (10), `probability` (6), `visualization` (8), `ambiguous` (10), `unsupported` (12).

### 6. Results for All Four Execution Modes (200 Questions)

| Mode | Col Acc (n=125) | Blueprint Acc (n=200) | Param Acc (n=200) | Clarification Acc (n=18) | Abstention Acc (n=17) | Exec Success | Result Valid | SLM Invocation Rate | Total Tokens | Avg Tokens | Avg Total Latency (ms) | Median Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deterministic** | `1.0000`* | `0.9050` | `0.9050` | `1.0000` | `0.8824` | `0.9565` (132/138) | `0.9565` | `0.00%` | `0` | `0.0` | `79.5` | `57.2` |
| **Selective SLM** | `1.0000`* | **`0.9250`** | **`0.9250`** | **`1.0000`** | `0.8824` | `0.9565` (132/138) | `0.9565` | **`11.00%`** | `47,731` | `238.7` | `430.4` | `60.9` |
| **Combined (SLM + Fallback)** | — | `0.8000` | `0.7800` | `0.7222` | `0.8824` | `0.8889` (128/144) | `0.8889` | `100.00%` | `370,811` | `1,854.1` | `2,614.2` | `2,697.1` |
| **SLM Only (`qwen3.5:0.8b`)** | — | `0.3600` | `0.3550` | `0.5556` | `0.9412` | `0.9804` (50/51) | `0.9804` | `100.00%` | `280,910` | `1,404.5` | `1,702.9` | `1,511.0` |

*\*Col Acc evaluated across questions with explicit expected columns when a plan was produced.*

### 7. Held-Out Split Results (`n=80`, Unseen Datasets & Phrasings)

| Mode | Held-Out Blueprint Acc | Held-Out Exec Success | Held-Out SLM Rate | Held-Out Tokens |
| :--- | :---: | :---: | :---: | :---: |
| **Deterministic** | `0.8375` | `0.9242` | `0.00%` | `0` |
| **Selective SLM** | **`0.8875`** | **`0.9242`** | `17.50%` | `30,807` |
| **Combined (SLM + Fallback)** | `0.7375` | `0.8308` | `100.00%` | `159,957` |
| **SLM Only (`qwen3.5:0.8b`)** | `0.3000` | `0.9333` | `100.00%` | `115,728` |

**Key Finding:** **Selective SLM** achieved the highest overall (`92.50%`) and held-out (`88.75%`) blueprint accuracy while invoking Qwen on only **11.0%** of queries — reducing token usage by **87.1%** compared to Combined mode (`47,731` vs `370,811` tokens) and cutting median latency from `2,697.1 ms` to `60.9 ms`.

### 8. Statistical Correctness, Regression, Date & Quality Verification
- **Independent Numerical Verification (`VERIFIED`):**
  - `time_series_trend` on `Month_Value_1.csv` (after `resolve_date_format("Period", "%d.%m.%Y")`) matched `scipy.stats.linregress` (`slope_per_day` delta `< 1e-4`, `r_squared` delta `< 1e-5`).
  - `linear_regression` `predictive_evaluation` on `boston.csv` (`RM`, `LSTAT` -> `MEDV`) matched independent `train_test_split(random_state=42)` + `statsmodels.OLS` (`test_mae`, `test_rmse`, `test_r_squared` delta `< 1e-5`).
  - `logistic_regression` `predictive_evaluation` on `sales_data.csv` matched independent stratified `train_test_split` + `sklearn.LogisticRegression` (`test_accuracy`, `test_f1`, `confusion_matrix` exact match).
- **Date-Format Resolution (`VERIFIED`):** `Month_Value_1.csv` `Period` (`01.02.2015`) triggers `request_information` with candidate formats `%d.%m.%Y` / `%m.%d.%Y`; after `resolve_date_format("Period", "%d.%m.%Y")`, `time_series_trend` and `line` visualization execute cleanly.
- **Data-Quality Reporting (`VERIFIED`):** `response_generator.py` surfaces `quality_report` integrity errors, warnings, suspicious observations, and statistical anomalies separately in user-facing explanations.

### 9. Remaining Limitations & Failed Tests
- **Standalone 0.8B SLM Blueprint Accuracy (`PARTIALLY VERIFIED` / `36.0%`):** `qwen3.5:0.8b` alone frequently emits `request_information` or misses multi-column parameters without deterministic routing/fallback.
- **Indirect Unseen Phrasings on Held-Out (`88.75%`):** 9 of 80 held-out questions (e.g., `"Summarize const_flag"` on a constant column, `"What is the box office budget of these titles?"` on `netflix_titles.csv`, or conversational correlation phrasings when SLM misclassifies) remain imperfect without fine-tuning.
- **Test Suite:** `pytest -q --ignore=tests/test_demo_data.py` — **109 passed, 0 failed** (including `tests/unit/test_milestone10_generalisation.py`).

### 10. Reproduction Commands
```bash
# 1. Full unit/integration regression suite (109 tests)
pytest -q --ignore=tests/test_demo_data.py

# 2. Live 200-question 4-mode generalisation benchmark (requires Ollama + qwen3.5:0.8b)
ollama serve &
python3 /home/akshit/.gemini/antigravity/brain/3c28333d-5c89-4746-b790-7bc90f15888a/scratch/benchmark_m10.py
```
