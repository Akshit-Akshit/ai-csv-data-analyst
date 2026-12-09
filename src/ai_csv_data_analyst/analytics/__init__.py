"""Deterministic analytical methods layer."""

from ai_csv_data_analyst.analytics.association_analysis import analyze_crosstab
from ai_csv_data_analyst.analytics.group_comparison import compare_groups
from ai_csv_data_analyst.analytics.hypothesis_testing import (
    run_chi_square_test,
    run_independent_t_test,
    run_one_sample_t_test,
    run_one_way_anova,
    run_paired_t_test,
)
from ai_csv_data_analyst.analytics.outlier_analysis import detect_outliers
from ai_csv_data_analyst.analytics.probability_analysis import (
    compute_conditional_probability,
    compute_distribution_probability,
    compute_empirical_probability,
)
from ai_csv_data_analyst.analytics.regression_analysis import (
    run_linear_regression,
    run_logistic_regression,
)
from ai_csv_data_analyst.analytics.time_series_analysis import analyze_time_series_trend

__all__ = [
    "detect_outliers",
    "compute_empirical_probability",
    "compute_conditional_probability",
    "compute_distribution_probability",
    "run_one_sample_t_test",
    "run_independent_t_test",
    "run_paired_t_test",
    "run_one_way_anova",
    "run_chi_square_test",
    "run_linear_regression",
    "run_logistic_regression",
    "compare_groups",
    "analyze_crosstab",
    "analyze_time_series_trend",
]
