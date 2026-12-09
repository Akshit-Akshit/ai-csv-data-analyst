# Experimental Conditions

- **Repository Commit:** `0af803993764d7da25a81a30ccee40ea07df0f55` (branch `feat/modular-blueprint-architecture`)
- **Hardware:** 12th Gen Intel Core i7-12650HX (20 CPUs), 14 GiB RAM, NVIDIA GeForce RTX 4050 Laptop GPU (5.6 GiB VRAM)
- **Python:** `3.11.17`
- **Dependencies:** `numpy 2.4.6`, `pandas 3.1.0`, `scipy 1.17.1`, `statsmodels 0.15.0`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `pytest 9.1.1`
- **Ollama:** `0.40.8` (`http://127.0.0.1:11434/v1`)
- **Model:** `qwen3.5:0.8b` (`752.39M` parameters, `Q8_0` quantization, `default_num_ctx=4096`)
- **Shared Inference Options:** `temperature=0.0`, `top_p=1.0`, `seed=42`, `max_tokens=1024`, `reasoning_effort="none"`, `response_format={"type": "json_object"}`
