"""
Unified Configuration Models for AI CSV Data Analyst.

Extends the foundational ProfilingConfig with LLM runtime, execution,
and caching configuration while preserving full backward compatibility.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ai_csv_data_analyst.config import ProfilingConfig


@dataclass(frozen=True)
class LLMRuntimeConfig:
    """Configuration for local OpenAI-compatible / Ollama SLM inference."""

    base_url: str = "http://127.0.0.1:11434/v1"
    model_name: str = "qwen3.5:0.8b"
    api_key: str = "ollama"
    timeout_seconds: float = 60.0
    temperature: float = 0.1
    max_tokens: int = 1024
    reasoning_effort: str | None = "none"
    request_retries: int = 2
    token_budget_per_call: int = 2048

    @classmethod
    def from_env(cls) -> "LLMRuntimeConfig":
        """Build configuration from environment variables with safe local defaults."""
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/"),
            model_name=os.environ.get("LLM_MODEL_NAME", "qwen3.5:0.8b"),
            api_key=os.environ.get("LLM_API_KEY", "ollama"),
            timeout_seconds=float(os.environ.get("LLM_TIMEOUT", "60.0")),
            temperature=float(os.environ.get("LLM_TEMPERATURE", "0.1")),
            max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "1024")),
            reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", "none"),
            request_retries=int(os.environ.get("LLM_REQUEST_RETRIES", "2")),
            token_budget_per_call=int(os.environ.get("LLM_TOKEN_BUDGET", "2048")),
        )


@dataclass(frozen=True)
class ExecutionConfig:
    """Configuration for deterministic analytical execution and resource bounds."""

    significance_level: float = 0.05
    max_workflow_steps: int = 10
    max_retries_per_step: int = 2
    large_file_threshold_bytes: int = 50 * 1024 * 1024  # 50 MB
    chunk_size_rows: int = 50_000
    sample_rows_for_large_files: int | None = None
    allow_llm_fallback_to_deterministic: bool = True
    selective_slm: bool = True
    artifact_dir: Path | None = None


@dataclass(frozen=True)
class CacheConfig:
    """Configuration for dataset profile and analytical result caching."""

    enabled: bool = True
    max_dataset_entries: int = 16
    max_result_entries: int = 128
    persist_history: bool = False
    history_path: Path | None = None


@dataclass(frozen=True)
class AnalystConfig:
    """Top-level configuration aggregating all subsystem configs."""

    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    llm: LLMRuntimeConfig = field(default_factory=LLMRuntimeConfig.from_env)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
