# Benchmark Protocol V1.0

1. **Isolation & Protection:** All experiment code, datasets, cases, oracles, runners, evaluation scripts, and reports reside exclusively under `experiments/benchmark_base_vs_engine/`. No production files in `src/` are modified.
2. **Two Mandatory Tracks:**
   - **Track 1 (End-to-End Comparison):** Base Qwen receives full serialized CSV when `file_size_bytes <= 10,000` (`fits_4k_context=True`). Datasets exceeding practical 4096-token context capacity are flagged in the `large_dataset_cohort` and never silently truncated. Integrated Qwen loads the exact same original CSV via `AnalyticalSession.load()`.
   - **Track 2 (Matched-Evidence Reasoning Comparison):** Both Base Qwen and Integrated Qwen receive a byte-identical neutral evidence packet (dimensions, column names, type hints, missing counts, 5-row sample) on 83 Track-2 cases, capturing raw proposed plans prior to deterministic fallback/execution.
3. **Paired Execution & Warm-Up:** A 3-case warm-up is executed before official timing and excluded from averages. Paired execution order (A vs B) is randomized per case with fixed seed `42`.
4. **Stability Experiment:** A predefined 20% sample (`48` cases) is repeated 3 times to measure variance.
5. **Pre-Registered Verdict Rules:**
   - *Improvement:* Integrated strict-success rate improves by $\ge 3$ percentage points, paired 95% cluster-bootstrap CI excludes 0, and critical-error rate does not increase.
   - *Degradation:* Strict-success rate decreases with statistical support, or critical-error rate materially increases.
   - *No Material Difference:* Difference within $\pm 3$ percentage points.
   - *Inconclusive:* Evidence does not establish a reliable conclusion.
