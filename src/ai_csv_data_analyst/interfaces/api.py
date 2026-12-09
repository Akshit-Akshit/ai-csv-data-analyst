"""Public Python API for Autonomous Blueprint-Driven CSV Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_csv_data_analyst.core.config import AnalystConfig
from ai_csv_data_analyst.orchestration.workflow_engine import AnalyticalSession


def analyze_csv(
    file_path: str | Path,
    question: str,
    delimiter: str | None = ",",
    use_llm: bool = True,
    config: AnalystConfig | None = None,
) -> dict[str, Any]:
    """
    One-shot helper to ingest, profile, assess quality, and answer a
    natural-language analytical question on a CSV dataset.
    """
    session = AnalyticalSession(config=config).load(file_path, delimiter=delimiter)
    return session.ask(question, use_llm=use_llm)


__all__ = ["AnalyticalSession", "analyze_csv"]
