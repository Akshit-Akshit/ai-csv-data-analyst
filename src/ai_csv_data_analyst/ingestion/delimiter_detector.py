"""Deterministic CSV delimiter detection."""

from __future__ import annotations

import csv
from dataclasses import dataclass

from ai_csv_data_analyst.config import ProfilingConfig


@dataclass(frozen=True)
class DelimiterDetectionResult:
    delimiter: str
    method: str
    confidence: float


def detect_delimiter(
    sample_text: str,
    candidates: tuple[str, ...] | None = None,
    default: str = ",",
) -> DelimiterDetectionResult:
    """Detect delimiter from a text sample using csv.Sniffer with frequency fallback."""
    cand = candidates or ProfilingConfig().candidate_delimiters
    if not sample_text or not sample_text.strip():
        return DelimiterDetectionResult(delimiter=default, method="default_empty", confidence=0.5)

    try:
        dialect = csv.Sniffer().sniff(sample_text[:8192], delimiters="".join(cand))
        if dialect.delimiter in cand:
            return DelimiterDetectionResult(delimiter=dialect.delimiter, method="csv_sniffer", confidence=0.95)
    except csv.Error:
        pass

    # Fallback: count consistent occurrences across first non-empty lines
    lines = [ln for ln in sample_text.splitlines()[:10] if ln.strip()]
    best_delim = default
    best_score = -1.0
    for d in cand:
        counts = [ln.count(d) for ln in lines]
        if counts and min(counts) > 0:
            consistency = 1.0 / (1.0 + (max(counts) - min(counts)))
            score = sum(counts) * consistency
            if score > best_score:
                best_score = score
                best_delim = d

    return DelimiterDetectionResult(
        delimiter=best_delim,
        method="line_consistency_fallback" if best_score > 0 else "default",
        confidence=0.75 if best_score > 0 else 0.5,
    )
