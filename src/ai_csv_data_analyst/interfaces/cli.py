"""Unified CLI helpers."""

from __future__ import annotations

import json
from pathlib import Path

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.config import AnalystConfig
from ai_csv_data_analyst.orchestration.workflow_engine import AnalyticalSession


def run_ask_command(
    file_path: str | Path,
    question: str,
    delimiter: str | None = ",",
    use_llm: bool = True,
    output_json: bool = False,
    profiling_config: ProfilingConfig | None = None,
    strict_mode: bool | None = None,
) -> int:
    """Execute an `--ask` natural-language analytical query from CLI."""
    cfg = AnalystConfig(profiling=profiling_config or ProfilingConfig())
    session = AnalyticalSession(config=cfg).load(
        file_path,
        delimiter=delimiter,
        strict_mode=strict_mode,
    )
    report = session.ask(question, use_llm=use_llm)
    if output_json:
        print(json.dumps(report, indent=2, default=str))
    else:
        exp = report["explanation"]
        print(f"Summary: {exp.get('summary', '')}")
        for f in exp.get("key_findings", []):
            print(f"  - {f}")
        for lim in exp.get("limitations", []):
            print(f"  [Limitation] {lim}")
    return 0
