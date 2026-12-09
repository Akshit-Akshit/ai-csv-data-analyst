"""Semantic variable classification beyond storage dtype."""

from __future__ import annotations

import re
from typing import Any

from ai_csv_data_analyst.profiler import ColumnStats
from ai_csv_data_analyst.profiling.profiling_schemas import ExtendedSemanticType
from ai_csv_data_analyst.types_and_roles import PhysicalType, SemanticRole

_ORDINAL_NAME_RE = re.compile(
    r"(rating|rank|tier|level|grade|priority|severity|stage|satisfaction|score|scale)",
    re.IGNORECASE,
)


def classify_semantic_type(col: ColumnStats) -> ExtendedSemanticType:
    """
    Map a profiled ColumnStats object into a granular ExtendedSemanticType
    using deterministic evidence.
    """
    if col.is_empty:
        return ExtendedSemanticType.UNKNOWN

    if col.distinct_count <= 1 and col.valid_count > 0:
        return ExtendedSemanticType.CONSTANT

    phys = col.physical_type
    role = col.semantic_role

    if role == SemanticRole.BOOLEAN_FLAG.value or phys == PhysicalType.BOOLEAN.value:
        return ExtendedSemanticType.BOOLEAN

    if role == SemanticRole.TIMESTAMP.value or phys == PhysicalType.DATETIME.value:
        return ExtendedSemanticType.DATETIME

    if role == SemanticRole.URL.value:
        return ExtendedSemanticType.URL

    if role == SemanticRole.IDENTIFIER.value:
        if phys in (PhysicalType.INTEGER.value, PhysicalType.FLOAT.value):
            return ExtendedSemanticType.NUMERIC_IDENTIFIER
        return ExtendedSemanticType.UNKNOWN if col.distinct_count == 0 else ExtendedSemanticType.CATEGORICAL

    # Binary numeric or categorical (exactly 2 distinct valid values)
    if col.distinct_count == 2 and col.valid_count >= 2:
        return ExtendedSemanticType.BINARY

    if phys in (PhysicalType.INTEGER.value, PhysicalType.FLOAT.value) and role == SemanticRole.MEASURE.value:
        # Check if low-cardinality integer with ordinal name
        if phys == PhysicalType.INTEGER.value and 2 < col.distinct_count <= 10 and _ORDINAL_NAME_RE.search(col.name):
            return ExtendedSemanticType.ORDINAL
        return ExtendedSemanticType.NUMERIC_MEASUREMENT

    if role == SemanticRole.CATEGORY.value:
        if 2 < col.distinct_count <= 10 and _ORDINAL_NAME_RE.search(col.name):
            return ExtendedSemanticType.ORDINAL
        return ExtendedSemanticType.CATEGORICAL

    if role == SemanticRole.FREE_TEXT.value:
        return ExtendedSemanticType.FREE_TEXT

    return ExtendedSemanticType.UNKNOWN
