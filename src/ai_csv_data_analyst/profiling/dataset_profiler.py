"""
Dataset Profiler Facade.

Delegates core statistical & invariant profiling to `profiler.py` so all
existing invariants and compatibility guarantees remain intact, while adding
ExtendedSemanticType classification and CompactDatasetProfile generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.profiler import DatasetProfile, profile_csv
from ai_csv_data_analyst.profiling.datetime_detector import detect_datetime_columns
from ai_csv_data_analyst.profiling.identifier_detector import detect_identifier_columns
from ai_csv_data_analyst.profiling.profiling_schemas import (
    CompactColumnSummary,
    CompactDatasetProfile,
)
from ai_csv_data_analyst.profiling.semantic_classifier import classify_semantic_type


def profile_dataset(
    file_path: str | Path,
    delimiter: str | None = ",",
    config: ProfilingConfig | None = None,
    strict_mode: bool | None = None,
) -> DatasetProfile:
    """Profile a CSV file using the deterministic profiling engine."""
    return profile_csv(
        file_path=file_path,
        delimiter=delimiter,
        config=config,
        strict_mode=strict_mode,
    )


def build_compact_profile(
    profile: DatasetProfile,
    dataset_id: str | None = None,
) -> CompactDatasetProfile:
    """Convert a full DatasetProfile into a token-efficient CompactDatasetProfile."""
    ds_id = dataset_id or profile.provenance.get("file_sha256", "")[:12] or Path(profile.file_path).stem
    dup_rows = int(profile.overview.get("excess_duplicate_rows", profile.summary.get("duplicate_row_count", 0)))

    compact_cols: dict[str, CompactColumnSummary] = {}
    for name, col in profile.column_profiles.items():
        ext_type = classify_semantic_type(col)
        num_summary = None
        if col.numeric_stats:
            num_summary = {
                "mean": col.numeric_stats.get("mean"),
                "median": col.numeric_stats.get("median"),
                "std": col.numeric_stats.get("std_dev"),
                "min": col.numeric_stats.get("min"),
                "max": col.numeric_stats.get("max"),
            }
        compact_cols[name] = CompactColumnSummary(
            name=name,
            physical_type=col.physical_type,
            semantic_role=col.semantic_role,
            extended_type=ext_type.value,
            missing_count=col.missing_count,
            missing_percentage=col.missing_percentage,
            distinct_count=col.distinct_count,
            is_constant=(col.distinct_count <= 1 and col.valid_count > 0),
            has_high_cardinality=col.has_high_cardinality,
            numeric_summary=num_summary,
            top_categories=col.most_frequent_values[:5] if not col.numeric_stats else [],
        )

    warnings = [
        f"{q.get('column', 'dataset')}: {q.get('message', '')}"
        for q in profile.quality_issues
    ]

    ambiguous_dt: dict[str, dict[str, Any]] = {}
    for name, col in profile.column_profiles.items():
        dt_s = col.datetime_stats
        if dt_s and int(dt_s.get("unresolved_ambiguous_count", 0)) > 0:
            samples = dt_s.get("sample_ambiguous_values", [])
            sep = "." if samples and "." in str(samples[0]) else "-" if samples and "-" in str(samples[0]) else "/"
            ambiguous_dt[name] = {
                "unresolved_count": int(dt_s["unresolved_ambiguous_count"]),
                "sample_values": samples,
                "candidate_formats": [f"DD{sep}MM{sep}YYYY (%d{sep}%m{sep}%Y)", f"MM{sep}DD{sep}YYYY (%m{sep}%d{sep}%Y)"],
            }

    return CompactDatasetProfile(
        dataset_id=ds_id,
        row_count=profile.row_count,
        column_count=profile.column_count,
        duplicate_row_count=dup_rows,
        columns=compact_cols,
        identifier_candidates=detect_identifier_columns(profile),
        datetime_candidates=detect_datetime_columns(profile),
        ambiguous_datetime_candidates=ambiguous_dt,
        quality_warnings=warnings,
    )
