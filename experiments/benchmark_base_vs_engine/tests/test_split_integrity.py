"""Integrity tests for Development, Validation, and Held-out splits."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_splits_and_category_balance() -> None:
    splits = json.loads((ROOT / "protocol/benchmark_splits.json").read_text())
    assert splits["total_cases"] == 240
    assert splits["splits"] == {"development": 60, "validation": 60, "held_out": 120}

    dev_ds = {json.loads(l)["dataset_id"] for l in (ROOT / "cases/development.jsonl").read_text().splitlines() if l.strip()}
    val_ds = {json.loads(l)["dataset_id"] for l in (ROOT / "cases/validation.jsonl").read_text().splitlines() if l.strip()}
    ho_ds = {json.loads(l)["dataset_id"] for l in (ROOT / "cases/held_out.jsonl").read_text().splitlines() if l.strip()}
    assert len(dev_ds) >= 4 and len(val_ds) >= 4 and len(ho_ds) >= 4
    assert dev_ds.isdisjoint(val_ds)
    assert dev_ds.isdisjoint(ho_ds)
    assert val_ds.isdisjoint(ho_ds)

    all_cats = Counter()
    for sp in ("development", "validation", "held_out"):
        for l in (ROOT / f"cases/{sp}.jsonl").read_text().splitlines():
            if l.strip():
                all_cats[json.loads(l)["task_category"]] += 1
    assert len(all_cats) == 12
    assert all(v == 20 for v in all_cats.values())
