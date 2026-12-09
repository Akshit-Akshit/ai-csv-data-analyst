"""
Execution Context for Auditable Workflow Runs.

Tracks execution IDs, timings, LLM token usage, cache hits, executed
blueprints, and cancellation state.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class ExecutionContext:
    """Per-run execution state and performance/audit telemetry."""

    execution_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    dataset_id: str | None = None
    question: str | None = None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    _start_perf: float = field(default_factory=time.perf_counter, repr=False)

    # Telemetry
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_latency_ms: float = 0.0
    python_execution_ms: float = 0.0
    blueprints_executed: list[str] = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    slm_invoked: bool = False
    routing_reason: str = ""
    audit_events: list[dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False

    def record_event(self, stage: str, message: str, details: dict[str, Any] | None = None) -> None:
        self.audit_events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "message": message,
                "details": details or {},
            }
        )

    def record_llm_usage(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        self.llm_calls += 1
        self.prompt_tokens += max(0, prompt_tokens)
        self.completion_tokens += max(0, completion_tokens)
        self.llm_latency_ms += max(0.0, latency_ms)

    def cancel(self, reason: str = "Cancelled by caller") -> None:
        self.cancelled = True
        self.record_event("cancellation", reason)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return round(self.cache_hits / total, 4) if total > 0 else 0.0

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start_perf) * 1000.0

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "dataset_id": self.dataset_id,
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_latency_ms": round(self.llm_latency_ms, 2),
            "python_execution_ms": round(self.python_execution_ms, 2),
            "total_elapsed_ms": round(self.elapsed_ms, 2),
            "blueprints_executed": list(self.blueprints_executed),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": self.cache_hit_rate,
            "slm_invoked": self.slm_invoked,
            "routing_reason": self.routing_reason,
            "cancelled": self.cancelled,
        }
