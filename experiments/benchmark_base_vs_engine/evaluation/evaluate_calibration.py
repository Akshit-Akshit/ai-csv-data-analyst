"""Evaluate Confidence Calibration and Abstention/Clarification Behavior."""
from __future__ import annotations

from typing import Any


def compute_calibration_summary(scored_records: list[dict[str, Any]]) -> dict[str, Any]:
    confs = [r.get("confidence", 0.0) for r in scored_records if isinstance(r.get("confidence"), (int, float))]
    succs = [1.0 if r.get("strict_success") else 0.0 for r in scored_records if isinstance(r.get("confidence"), (int, float))]
    if not confs:
        return {"n": 0, "mean_confidence": None, "brier_score": None}
    brier = sum((c - s) ** 2 for c, s in zip(confs, succs)) / len(confs)
    return {
        "n": len(confs),
        "mean_confidence": round(sum(confs) / len(confs), 4),
        "mean_strict_success": round(sum(succs) / len(succs), 4),
        "brier_score": round(brier, 4),
    }
