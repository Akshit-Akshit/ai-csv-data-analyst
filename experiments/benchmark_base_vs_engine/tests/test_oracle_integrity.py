"""Integrity tests for Oracle isolation, independent calculation, and schema completeness."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_oracle_completeness_and_isolation() -> None:
    total = 0
    for sp in ("development", "validation", "held_out"):
        cases = [json.loads(l) for l in (ROOT / f"cases/{sp}.jsonl").read_text().splitlines() if l.strip()]
        oracles = [json.loads(l) for l in (ROOT / f"oracle/{sp}_oracle.jsonl").read_text().splitlines() if l.strip()]
        assert len(cases) == len(oracles)
        total += len(cases)
        for c, o in zip(cases, oracles):
            assert c["case_id"] == o["case_id"]
            assert "reference_results" not in c
            assert "expected_decision" not in c
            assert "acceptable_blueprints" not in c
            assert o["expected_decision"] in ("execute", "clarify", "abstain")
    assert total == 240
