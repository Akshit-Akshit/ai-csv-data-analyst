# Benchmark V1.0: Base Qwen SLM vs Qwen + Analytical Engine

Controlled comparative benchmark evaluating whether integrating `qwen3.5:0.8b` with the AI CSV Data Analyst engine improves, maintains, or degrades analytical reasoning and final analytical performance.

## Configurations
- **Configuration A (`base_qwen`):** Standalone `qwen3.5:0.8b` via Ollama (`/v1/chat/completions`, `temperature=0`, `seed=42`, `reasoning_effort="none"`). Zero access to `AnalyticalSession`, `BlueprintRegistry`, Python, Pandas, or SciPy.
- **Configuration B (`integrated_engine`):** Full `AnalyticalSession` (`selective` routing mode) using the same `qwen3.5:0.8b` model. Captures both pre-fallback raw Qwen proposals and post-validation final execution results via non-invasive wrapper instrumentation.
- **Configuration C (`deterministic_control`):** `AnalyticalSession` with `routing_mode="deterministic"` (SLM disabled) as a diagnostic control.

## Running
```bash
# Verify integrity tests
pytest -v experiments/benchmark_base_vs_engine/tests/

# Run full paired benchmark (Track 1 + Track 2 + 20% stability)
python3 experiments/benchmark_base_vs_engine/runners/run_paired_benchmark.py
```
