"""Analytical Result Cache keyed by dataset_id, blueprint_id, version, and params."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any

from ai_csv_data_analyst.core.schemas import AnalysisResult


class ResultCache:
    """LRU cache for validated deterministic AnalysisResult objects."""

    def __init__(self, max_entries: int = 128) -> None:
        self.max_entries = max(1, max_entries)
        self._store: OrderedDict[str, AnalysisResult] = OrderedDict()

    @staticmethod
    def make_key(
        dataset_id: str,
        blueprint_id: str,
        blueprint_version: str,
        parameters: dict[str, Any],
    ) -> str:
        payload = json.dumps(
            {
                "dataset_id": dataset_id,
                "blueprint_id": blueprint_id,
                "blueprint_version": blueprint_version,
                "parameters": parameters,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> AnalysisResult | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, result: AnalysisResult) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = result
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)
