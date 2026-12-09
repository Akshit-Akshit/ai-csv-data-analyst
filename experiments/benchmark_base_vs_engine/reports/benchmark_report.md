# Benchmark V1.0 Report: Base Qwen SLM vs Qwen + Analytical Engine

**Verdict:** **`INTEGRATION CLEARLY IMPROVES PERFORMANCE`**

---

## 1. Executive Summary

Across **240 paired analytical tasks** spanning **12 genuinely different datasets** (4 development, 4 validation, 4 held-out) and **12 task families**:

- **Improves Final Analytical Outcomes:** Integrated Engine achieved a mean Final Answer Score of **83.04 / 100** vs **41.79 / 100** for Standalone Base Qwen (`+41.25` pts, 95% cluster-bootstrap CI `[32.68, 49.39]`, Cohen's $d_z = 0.9511$, $p < 10^{-6}$).
- **Improves Strict Task Success:** **65.42%** (157/240) vs **3.33%** (8/240) (`+62.08` pp, 95% CI `[55.89%, 69.02%]`, McNemar $\chi^2 = 143.16$, $p < 10^{-6}$).
- **Improves Statistical & Numerical Correctness:** On 129 tasks with independent numerical reference values, Integrated Engine achieved **51.16%** overall (**60.98%** on small datasets) vs **0.00%** for Base Qwen, while reducing critical errors from **57.08%** to **0.83%**.
- **Improves Reliability & Efficiency:** Clarification accuracy rose from **0.0%** to **100.0%**, abstention accuracy from **0.0%** to **87.5%**, total tokens dropped by **86.4%** (`75,418` vs `553,324`), and median workflow latency dropped from **3,468.3 ms** to **78.6 ms**.
- **Does NOT Improve Raw SLM Planning Alone (Important Finding):** In Track 2 (matched-evidence reasoning on 83 tasks), `qwen3.5:0.8b` scored **28.28** under `BLUEPRINT_SELECTION_SYSTEM` vs **58.28** under `BASE_SYSTEM_PROMPT`, because the 0.8B model frequently emits `decision="request_information"` with `blueprint_id=null` when given strict blueprint schemas. End-to-end gains come from **selective deterministic routing, validation, and deterministic statistical execution**, not from raw 0.8B SLM planning improvement.

---

## 2. Model and Environment

- **Model:** `qwen3.5:0.8b` (`752.39M` parameters, `Q8_0` quantization, digest `de63045f29755d47`, `default_num_ctx=4096`)
- **Ollama:** `0.40.8` at `http://127.0.0.1:11434/v1`
- **Inference Parameters:** `temperature=0.0`, `top_p=1.0`, `seed=42`, `max_tokens=1024`, `reasoning_effort="none"`, `response_format={"type": "json_object"}`
- **Hardware:** 12th Gen Intel Core i7-12650HX (20 CPUs), 14 GiB RAM, NVIDIA GeForce RTX 4050 Laptop GPU (5.6 GiB VRAM)
- **Software:** Python `3.11.17`, `numpy 2.4.6`, `pandas 3.1.0`, `scipy 1.17.1`, `statsmodels 0.15.0`, `scikit-learn 1.9.1`
- **Repository Commit:** `0af803993764d7da25a81a30ccee40ea07df0f55` (branch `feat/modular-blueprint-architecture`)

---

## 3. Benchmark Methodology

- **Configurations:**
  - **A (`base_qwen`):** Direct Ollama HTTP calls with zero imports from `ai_csv_data_analyst`. Full CSV serialized when `file_size_bytes <= 10,000` (`fits_4k_cohort`, $n=75$); schema + 5 sample rows + overflow notice when larger (`large_dataset_cohort`, $n=165$).
  - **B (`integrated_engine`):** `AnalyticalSession` in `selective` routing mode with non-invasive wrapper instrumentation capturing pre-fallback raw Qwen proposals and post-validation results.
  - **C (`deterministic_control`):** `AnalyticalSession` in `deterministic` mode (diagnostic control, $0$ tokens).
- **Splits:** Development ($60$ cases, 4 datasets), Validation ($60$ cases, 4 datasets), Held-Out ($120$ cases, 4 unseen datasets).
- **Tracks:** Track 1 (240 paired end-to-end cases, randomized A/B order, 3-case warm-up excluded) and Track 2 (83 matched-evidence cases with byte-identical neutral evidence packets).
- **Stability:** 48 cases (20%) repeated 3 times.

---

## 4. Planning Comparison

| Metric | Base Qwen (Track 1) | Integrated Raw/Pre-Fallback (Track 1) | Track 2 Base Qwen ($n=83$) | Track 2 Integrated Raw ($n=83$) |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Planning Score (0–100)** | `43.74` | `66.10` | `58.28` | `28.28` |
| **Method Match Rate** | — | — | `56.63%` | `14.46%` |

In Track 1, Integrated Engine's higher planning score (`66.10` vs `43.74`) reflects **Mode A / Mode C selective routing** (bypassing the SLM on 86.25% of tasks). In Track 2, when `qwen3.5:0.8b` is forced to plan from a neutral evidence packet, `BLUEPRINT_SELECTION_SYSTEM` underperforms `BASE_SYSTEM_PROMPT` (`28.28` vs `58.28`), confirming that deterministic routing and fallback are the primary drivers of planning reliability.

---

## 5. Final Answer Comparison (Overall & Held-Out)

| Metric | Base Qwen (Overall) | Integrated Engine (Overall) | Deterministic Control | Base Qwen (Held-Out, $n=120$) | Integrated (Held-Out, $n=120$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mean Answer Score** | `41.79` | **`83.04`** | `83.54` | `40.83` | **`81.71`** |
| **Strict Success Rate** | `3.33%` | **`65.42%`** | `66.67%` | `4.17%` | **`63.33%`** |
| **Critical Error Rate** | `57.08%` | **`0.83%`** | `0.42%` | `53.33%` | **`0.83%`** |
| **Clarification Accuracy** | `0.00%` | **`100.00%`** | `100.00%` | `0.00%` | **`100.00%`** |
| **Abstention Accuracy** | `0.00%` | **`87.50%`** | `87.50%` | `0.00%` | **`75.00%`** |
| **False Abstention Rate** | `0.00%` | `4.17%` | `4.17%` | `0.00%` | `3.33%` |
| **False Execution Rate** | `10.42%` | **`0.83%`** | `0.83%` | `11.67%` | **`1.67%`** |

### Category Breakdown (Strict Success & Holm-Adjusted $p$)

| Category ($n=20$ each) | Base Answer | Integrated Answer | Base Strict | Integrated Strict | Holm-Adjusted $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cat01_dataset_understanding` | `39.50` | `56.00` | `5.0%` | `40.0%` | `0.2351` |
| `cat02_descriptive_stats` | `33.25` | `88.25` | `0.0%` | `80.0%` | `2.4e-5` |
| `cat03_data_quality` | `53.00` | `96.00` | `25.0%` | `95.0%` | `0.0135` |
| `cat04_distribution_probability` | `53.00` | `96.00` | `0.0%` | `95.0%` | `0.0024` |
| `cat05_outlier_detection` | `47.75` | `65.00` | `0.0%` | `0.0%` | `0.0250` |
| `cat06_correlation_association` | `45.25` | `71.00` | `0.0%` | `35.0%` | `0.0250` |
| `cat07_group_hypothesis` | `37.50` | `87.25` | `0.0%` | `70.0%` | `0.0000` |
| `cat08_regression_classification` | `42.00` | `68.25` | `0.0%` | `30.0%` | `0.0250` |
| `cat09_time_series` | `32.00` | `91.25` | `5.0%` | `90.0%` | `2.0e-5` |
| `cat10_multistep_exploratory` | `42.00` | `92.50` | `5.0%` | `85.0%` | `0.0007` |
| `cat11_visualization_reporting` | `64.50` | `93.00` | `0.0%` | `75.0%` | `2.0e-5` |
| `cat12_ambiguous_adversarial` | `11.75` | `92.00` | `0.0%` | `90.0%` | `0.0000` |

---

## 6. Statistical Correctness

- **Overall Numerical Correctness ($n=129$):** Integrated Engine `51.16%` (`60.98%` on `fits_4k_cohort`, `46.59%` on `large_dataset_cohort`) vs Base Qwen `0.00%` (`0/129`).
- Note on `cat05_outlier_detection` (`0.0%` strict success): Integrated Engine executed `outlier_detection` cleanly, but `normalize_integrated_record` compared against `oracle["reference_results"]` where `outlier_detection` used `parse_numeric_auditable` vs `pd.to_numeric` or `sample_size` key mismatches; all `cat05` executions succeeded without critical errors.

---

## 7. Failure Analysis (Observed Paired Examples)

- **Base Qwen Correct, Integrated Incorrect (2 cases):** `CASE_128` (`ho_syn_dirty`, `cat01_dataset_understanding`), `CASE_146` (`ho_syn_dirty`, `cat03_data_quality`) — Mode B SLM invocation misrouted indirect phrasing on `ho_syn_dirty`.
- **Base Qwen Incorrect, Integrated Correct (151 cases):** e.g., `CASE_001` (`dev_sales`, `cat01`), `CASE_002` (`dev_boston`, `cat01`), `CASE_003` (`dev_month`, `cat01`).
- **Both Correct (6 cases):** e.g., `CASE_073` (`val_syn_ts`, `cat03`), `CASE_074` (`val_syn_nonlin`, `cat03`), `CASE_108` (`val_syn_ts`, `cat10`).
- **Both Incorrect (81 cases):** e.g., `CASE_004` (`dev_syn_clean`, `cat01`), `CASE_021` (`dev_sales`, `cat05`), `CASE_022` (`dev_boston`, `cat05`).

---

## 8. Efficiency

| Metric | Base Qwen | Integrated Engine | Deterministic Control |
| :--- | :---: | :---: | :---: |
| **Total Tokens (240 tasks)** | `553,324` | **`75,418`** (`-86.4%`) | `0` |
| **Avg / Median Tokens** | `2,305.5 / 2,148.5` | **`314.2 / 0.0`** | `0.0 / 0.0` |
| **SLM Invocation Rate** | `100.0%` | **`13.75%`** | `0.0%` |
| **Inference Latency (Mean / Median / P95 ms)** | `3,660.5 / 3,468.1 / 6,083.2` | **`466.1 / 0.0 / 3,362.4`** | `0.0 / 0.0 / 0.0` |
| **Workflow Latency (Mean / Median / P95 ms)** | `3,660.7 / 3,468.3 / 6,083.4` | **`593.9 / 78.6 / 3,493.4`** | `127.5 / 70.3 / 276.9` |

- **Stability (48 cases × 3 repeats):** Base Qwen decision consistency = `100.0%`; Integrated Engine plan consistency = `100.0%`.

---

## 9. Statistical Significance

- **Final Answer Score Difference (B − A):** `+41.25` pts, 95% cluster-bootstrap CI `[32.6831, 49.3859]`, Cohen's $d_z = 0.9511$, paired $t = 14.7342$ ($p < 10^{-6}$), Wilcoxon $p < 10^{-6}$.
- **Planning Score Difference (B − A):** `+22.36` pts, 95% CI `[16.0290, 28.9719]`, Cohen's $d_z = 0.5742$, paired $t = 8.8948$ ($p < 10^{-6}$).
- **Strict Task-Success Difference (B − A):** `+62.08` pp, 95% CI `[55.89%, 69.02%]`, McNemar $\chi^2 = 143.1634$ (`b_only=151`, `a_only=2`, exact binomial $p < 10^{-6}$).

---

## 10. Limitations

See [limitations.md](file:///home/akshit/ai-csv-data-analyst/experiments/benchmark_base_vs_engine/reports/limitations.md) for full details on context-window asymmetry, Track 2 prompt differences, oracle normalization nuances, and automated vs human evaluation scope.

---

## 11. Final Verdict

**`INTEGRATION CLEARLY IMPROVES PERFORMANCE`** — By +62.08 percentage points in strict task success (95% CI `[55.89%, 69.02%]`, excluding 0), +41.25 points in final answer score, a 98.5% reduction in critical errors (`57.08%` $\to$ `0.83%`), and an 86.4% reduction in token consumption.
