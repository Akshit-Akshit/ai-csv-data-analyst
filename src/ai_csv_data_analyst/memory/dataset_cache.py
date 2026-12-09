"""In-memory Dataset Profile & Quality Cache keyed by content hash (dataset_id) and config."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any

from ai_csv_data_analyst.config import ProfilingConfig


class DatasetCache:
    """LRU cache for ingested/profiled dataset artifacts keyed by dataset_id + config."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max(1, max_entries)
        self._store: OrderedDict[str, Any] = OrderedDict()

    @staticmethod
    def make_key(dataset_id: str, config: ProfilingConfig | None = None) -> str:
        if config is None:
            return dataset_id
        payload = json.dumps(
            {
                "dataset_id": dataset_id,
                "delimiter": config.delimiter,
                "encoding": config.encoding,
                "strict_mode": config.strict_mode,
                "missing_tokens": config.missing_tokens,
                "per_col": sorted(config.per_column_missing_tokens.items()),
                "case_sensitive": config.case_sensitive_missing,
            },
            sort_keys=True,
        )
        cfg_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        return f"{dataset_id}:{cfg_hash}"

    def get(self, key: str) -> Any | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value: Any) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()
