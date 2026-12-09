"""Deterministic statistical computing layer."""

from ai_csv_data_analyst.statistics.correlation_analysis import (
    compute_categorical_association,
    compute_correlation,
    compute_correlation_matrix,
)
from ai_csv_data_analyst.statistics.descriptive_statistics import compute_descriptive_statistics
from ai_csv_data_analyst.statistics.distribution_analysis import analyze_distribution
from ai_csv_data_analyst.statistics.frequency_analysis import compute_frequency_analysis
from ai_csv_data_analyst.statistics.statistical_validation import (
    extract_clean_numeric,
    extract_clean_pair,
)

__all__ = [
    "compute_descriptive_statistics",
    "compute_frequency_analysis",
    "analyze_distribution",
    "compute_correlation",
    "compute_correlation_matrix",
    "compute_categorical_association",
    "extract_clean_numeric",
    "extract_clean_pair",
]
