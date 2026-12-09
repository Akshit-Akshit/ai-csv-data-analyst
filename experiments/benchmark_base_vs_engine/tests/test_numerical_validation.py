"""Unit tests for metric-specific numerical tolerances."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.validate_numerical_results import validate_numerical_against_oracle


def test_numerical_tolerances() -> None:
    refs = {"mean": 50.0, "p_value": 0.001}
    tols = {"mean": {"abs": 0.01, "rel": 0.001}, "p_value": {"abs": 0.001, "rel": 0.05}}

    ok = validate_numerical_against_oracle({"mean": 50.005, "p_value": 0.0012}, refs, tols)
    assert ok["passed"] is True

    bad = validate_numerical_against_oracle({"mean": 55.0, "p_value": 0.001}, refs, tols)
    assert bad["passed"] is False
