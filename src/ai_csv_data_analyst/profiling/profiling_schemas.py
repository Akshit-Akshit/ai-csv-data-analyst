"""Schemas for extended semantic classification and compact LLM-ready profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ExtendedSemanticType(str, Enum):
    """Granular semantic variable types beyond storage dtype."""

    NUMERIC_MEASUREMENT = "numeric_measurement"
    NUMERIC_IDENTIFIER = "numeric_identifier"
    CATEGORICAL = "categorical"
    BINARY = "binary"
    ORDINAL = "ordinal"
    FREE_TEXT = "free_text"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    CONSTANT = "constant"
    URL = "url"
    UNKNOWN = "unknown"


@dataclass
class CompactColumnSummary:
    """Token-efficient column summary for SLM context."""

    name: str
    physical_type: str
    semantic_role: str
    extended_type: str
    missing_count: int
    missing_percentage: float
    distinct_count: int
    is_constant: bool = False
    has_high_cardinality: bool = False
    numeric_summary: dict[str, Any] | None = None
    top_categories: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "physical_type": self.physical_type,
            "semantic_role": self.semantic_role,
            "extended_type": self.extended_type,
            "missing_pct": round(self.missing_percentage, 2),
            "distinct": self.distinct_count,
        }
        if self.is_constant:
            d["is_constant"] = True
        if self.has_high_cardinality:
            d["high_cardinality"] = True
        if self.numeric_summary:
            d["stats"] = self.numeric_summary
        if self.top_categories:
            d["top_values"] = self.top_categories[:5]
        return d


@dataclass
class CompactDatasetProfile:
    """Compact, progressive-expansion-ready dataset profile for SLM consumption."""

    dataset_id: str
    row_count: int
    column_count: int
    duplicate_row_count: int
    columns: dict[str, CompactColumnSummary] = field(default_factory=dict)
    identifier_candidates: list[str] = field(default_factory=list)
    datetime_candidates: list[str] = field(default_factory=list)
    ambiguous_datetime_candidates: dict[str, dict[str, Any]] = field(default_factory=dict)
    quality_warnings: list[str] = field(default_factory=list)

    def to_overview_dict(self) -> dict[str, Any]:
        """Level 1 context: minimal dimensions + column names/types only."""
        return {
            "dataset_id": self.dataset_id,
            "rows": self.row_count,
            "columns": self.column_count,
            "duplicate_rows": self.duplicate_row_count,
            "column_types": {
                name: col.extended_type for name, col in self.columns.items()
            },
            "identifier_candidates": self.identifier_candidates,
            "datetime_candidates": self.datetime_candidates,
        }

    def to_relevant_columns_dict(self, target_columns: list[str]) -> dict[str, Any]:
        """Level 2/3 context: overview + detailed summaries only for relevant columns."""
        selected = {
            name: self.columns[name].to_dict()
            for name in target_columns
            if name in self.columns
        }
        return {
            "dataset_id": self.dataset_id,
            "rows": self.row_count,
            "columns": self.column_count,
            "selected_columns": selected,
            "quality_warnings": self.quality_warnings[:10],
        }
