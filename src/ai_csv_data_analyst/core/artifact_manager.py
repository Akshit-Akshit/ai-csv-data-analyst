"""
Artifact Manager for Safely Persisting Charts and Reports.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any


class ArtifactManager:
    """Manages output paths for generated plots, JSON profiles, and reports."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        if base_dir is None:
            self.base_dir = Path(tempfile.mkdtemp(prefix="ai_csv_analyst_"))
        else:
            self.base_dir = Path(base_dir)
            self.base_dir.mkdir(parents=True, exist_ok=True)
        self._artifacts: list[Path] = []

    def allocate_path(self, filename: str) -> Path:
        safe_name = Path(filename).name
        target = self.base_dir / safe_name
        self._artifacts.append(target)
        return target

    def save_json(self, filename: str, payload: dict[str, Any]) -> Path:
        target = self.allocate_path(filename)
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return target

    def save_text(self, filename: str, content: str) -> Path:
        target = self.allocate_path(filename)
        target.write_text(content, encoding="utf-8")
        return target

    @property
    def artifacts(self) -> list[Path]:
        return list(self._artifacts)
