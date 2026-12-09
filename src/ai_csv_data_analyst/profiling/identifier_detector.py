"""Identifier candidate detection from profiled columns."""

from __future__ import annotations

from ai_csv_data_analyst.profiler import DatasetProfile
from ai_csv_data_analyst.types_and_roles import SemanticRole


def detect_identifier_columns(profile: DatasetProfile) -> list[str]:
    """Return column names classified as identifier candidates."""
    candidates: list[str] = []
    for name, col in profile.column_profiles.items():
        if col.semantic_role == SemanticRole.IDENTIFIER.value:
            candidates.append(name)
        elif col.identifier_stats and col.identifier_stats.get("is_candidate_key"):
            candidates.append(name)
    return sorted(set(candidates))
