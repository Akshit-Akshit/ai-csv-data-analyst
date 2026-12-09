# Comparative Analysis: Track 1, Track 2, and Context Cohorts

## 1. Track 1 Context Cohorts (`fits_4k_cohort` vs `large_dataset_cohort`)

| Cohort | Config | $n$ | Answer Score | Strict Success | Numerical Correctness | Critical Errors | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fits_4k_cohort`** | Base Qwen | 75 | `38.93` | `8.00%` | `0.00%` (`0/41`) | `40.00%` | `2,321.9` |
| **`fits_4k_cohort`** | Integrated Engine | 75 | `84.80` | `68.00%` | `60.98%` (`25/41`) | `1.33%` | `233.3` |
| **`large_dataset_cohort`** | Base Qwen | 165 | `43.09` | `1.21%` | `0.00%` (`0/88`) | `64.85%` | `2,298.1` |
| **`large_dataset_cohort`** | Integrated Engine | 165 | `82.24` | `64.24%` | `46.59%` (`41/88`) | `0.61%` | `351.0` |

Even when the entire CSV fits in Base Qwen's 4096-token context (`fits_4k_cohort`), Base Qwen achieves **0.00%** numerical correctness and **40.00%** critical errors, demonstrating that a 0.8B SLM cannot perform reliable statistical computation from serialized CSV text without deterministic Python execution.

## 2. Integrated Engine vs Deterministic Control

- Integrated Engine (`selective` mode): `83.04` answer score, `65.42%` strict success, `51.16%` numerical correctness, `75,418` tokens, `593.9 ms` mean latency.
- Deterministic Control: `83.54` answer score, `66.67%` strict success, `50.39%` numerical correctness, `0` tokens, `127.5 ms` mean latency.
- **Interpretation:** On this 240-case suite, `qwen3.5:0.8b` does not outperform deterministic routing overall (`-1.25` pp strict success vs Deterministic Control, while improving numerical correctness slightly `+0.77` pp), highlighting that **deterministic execution and validation** provide the core reliability, while `qwen3.5:0.8b` adds natural-language explanation and fallback interpretation on unfamiliar phrasing.
