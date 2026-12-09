"""Encoding detection wrapper around the deterministic loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.loader import _detect_encoding_and_peek


@dataclass(frozen=True)
class EncodingDetectionResult:
    encoding: str
    has_bom: bool
    sample_text: str


def detect_encoding(
    file_path: str | Path,
    preferred_encoding: str | None = None,
    fallbacks: tuple[str, ...] | None = None,
) -> EncodingDetectionResult:
    """Detect file encoding and UTF-8 BOM without loading the entire file."""
    cfg = ProfilingConfig()
    enc, has_bom, sample = _detect_encoding_and_peek(
        path=Path(file_path),
        preferred_encoding=preferred_encoding,
        fallbacks=fallbacks or cfg.fallback_encodings,
    )
    return EncodingDetectionResult(encoding=enc, has_bom=has_bom, sample_text=sample)
