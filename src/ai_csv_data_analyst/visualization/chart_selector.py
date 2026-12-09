"""Chart Selection Rules Based on Variable Semantic Types."""

from __future__ import annotations

from ai_csv_data_analyst.profiling.profiling_schemas import ExtendedSemanticType


def select_chart_type(
    col_x_type: str,
    col_y_type: str | None = None,
) -> str:
    """Select an appropriate chart type from variable semantic types."""
    numeric_types = {
        ExtendedSemanticType.NUMERIC_MEASUREMENT.value,
        ExtendedSemanticType.ORDINAL.value,
    }
    cat_types = {
        ExtendedSemanticType.CATEGORICAL.value,
        ExtendedSemanticType.BINARY.value,
        ExtendedSemanticType.BOOLEAN.value,
    }

    if col_y_type is None:
        if col_x_type in numeric_types:
            return "histogram"
        if col_x_type in cat_types:
            return "bar"
        return "bar"

    if col_x_type in numeric_types and col_y_type in numeric_types:
        return "scatter"
    if (col_x_type in cat_types and col_y_type in numeric_types) or (
        col_x_type in numeric_types and col_y_type in cat_types
    ):
        return "box"
    if col_x_type == ExtendedSemanticType.DATETIME.value and col_y_type in numeric_types:
        return "line"
    return "bar"
