"""Auditable Planning & Execution History with Optional Persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ExecutionHistoryEntry:
    execution_id: str
    dataset_id: str
    question: str
    intent: str
    selected_blueprints: list[str]
    rationale: str
    success: bool
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "dataset_id": self.dataset_id,
            "question": self.question,
            "intent": self.intent,
            "selected_blueprints": list(self.selected_blueprints),
            "rationale": self.rationale,
            "success": self.success,
            "timestamp": self.timestamp,
        }


class ExecutionHistory:
    """Auditable log of analytical planning & execution decisions."""

    def __init__(self, persist_path: str | Path | None = None) -> None:
        self._entries: list[ExecutionHistoryEntry] = []
        self.persist_path = Path(persist_path) if persist_path else None

    def record(self, entry: ExecutionHistoryEntry) -> None:
        self._entries.append(entry)
        if self.persist_path is not None:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.persist_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry.to_dict(), default=str) + "\n")

    def list_entries(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._entries]
