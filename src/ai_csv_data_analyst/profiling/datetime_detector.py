"""Datetime candidate detection from profiled columns."""

from __future__ import annotations

from ai_csv_data_analyst.profiler import DatasetProfile
from ai_csv_data_analyst.types_and_roles import PhysicalType, SemanticRole


def detect_datetime_columns(profile: DatasetProfile) -> list[str]:
    """Return column names classified as datetime / timestamp candidates."""
    candidates: list[str] = []
    for name, col in profile.column_profiles.items():
        if (
            col.semantic_role == SemanticRole.TIMESTAMP.value
            or col.physical_type == PhysicalType.DATETIME.value
            or col.datetime_stats is not None
        ):
            candidates.append(name)
    return sorted(set(candidates))
