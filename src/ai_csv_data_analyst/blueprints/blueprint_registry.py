"""
Central Analytical Blueprint Registry.

Registers validated, versioned analytical blueprints bound to deterministic
Python execution functions. The SLM selects from this whitelist only.
"""

from __future__ import annotations

from typing import Any, Callable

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
from ai_csv_data_analyst.blueprints.blueprint_schemas import (
    BlueprintParameter,
    BlueprintSpec,
)
from ai_csv_data_analyst.core.exceptions import BlueprintError
from ai_csv_data_analyst.statistics.correlation_analysis import (
    compute_correlation,
    compute_correlation_matrix,
)
from ai_csv_data_analyst.statistics.descriptive_statistics import compute_descriptive_statistics
from ai_csv_data_analyst.statistics.distribution_analysis import analyze_distribution
from ai_csv_data_analyst.statistics.frequency_analysis import compute_frequency_analysis


class BlueprintRegistry:
    """Whitelist registry of versioned analytical blueprints."""

    def __init__(self) -> None:
        self._specs: dict[str, BlueprintSpec] = {}

    def register(self, spec: BlueprintSpec) -> None:
        if not spec.blueprint_id:
            raise BlueprintError("Blueprint ID cannot be empty.")
        if spec.execution_fn is None:
            raise BlueprintError(f"Blueprint '{spec.blueprint_id}' has no bound execution function.")
        self._specs[spec.blueprint_id] = spec

    def get(self, blueprint_id: str) -> BlueprintSpec:
        if blueprint_id not in self._specs:
            raise BlueprintError(
                f"Unknown blueprint '{blueprint_id}'. Must be one of: {sorted(self._specs.keys())}"
            )
        return self._specs[blueprint_id]

    def has(self, blueprint_id: str) -> bool:
        return blueprint_id in self._specs

    def list_ids(self) -> list[str]:
        return sorted(self._specs.keys())

    def list_specs(self, category: str | None = None) -> list[BlueprintSpec]:
        specs = list(self._specs.values())
        if category:
            specs = [s for s in specs if s.category == category]
        return sorted(specs, key=lambda s: s.blueprint_id)

    def to_compact_catalog(self) -> list[dict[str, Any]]:
        return [s.to_compact_dict() for s in self.list_specs()]


def _build_builtin_blueprints() -> list[BlueprintSpec]:
    return [
        BlueprintSpec(
            blueprint_id="descriptive_stats_numeric",
            name="Numeric Descriptive Statistics",
            version="1.0.0",
            category="descriptive_statistics",
            description="Compute mean, median, mode, min, max, quartiles, IQR, variance, std dev, skewness, and kurtosis.",
            purpose="Summarize the central tendency, spread, and shape of a numeric variable.",
            supported_questions=["average", "mean", "median", "summary", "spread", "std", "min", "max", "describe"],
            supported_variable_types=["numeric_measurement", "ordinal"],
            min_sample_size=1,
            required_columns={"column": "numeric"},
            assumptions=["Values represent meaningful numeric measurements (not identifiers)."],
            parameters=[
                BlueprintParameter("column", "column", required=True, description="Numeric column name"),
                BlueprintParameter("ddof", "int", required=False, default=1, allowed_values=(0, 1)),
            ],
            execution_function_name="compute_descriptive_statistics",
            execution_fn=compute_descriptive_statistics,
            interpretation_guidance="Compare mean vs median to check skewness; report effective sample size n.",
        ),
        BlueprintSpec(
            blueprint_id="categorical_frequency",
            name="Categorical Frequency Analysis",
            version="1.0.0",
            category="descriptive_statistics",
            description="Compute category counts, proportions, mode, cardinality, and Shannon entropy.",
            purpose="Summarize the distribution of a categorical, binary, or boolean column.",
            supported_questions=["counts", "frequency", "most common", "breakdown", "proportion", "categories", "how many"],
            supported_variable_types=["categorical", "binary", "boolean"],
            min_sample_size=1,
            required_columns={"column": "categorical"},
            parameters=[
                BlueprintParameter("column", "column", required=True),
                BlueprintParameter("top_n", "int", required=False, default=20),
            ],
            execution_function_name="compute_frequency_analysis",
            execution_fn=compute_frequency_analysis,
            interpretation_guidance="Highlight dominant categories, proportions, and cardinality.",
        ),
        BlueprintSpec(
            blueprint_id="distribution_analysis",
            name="Distribution & Normality Analysis",
            version="1.0.0",
            category="distributions",
            description="Analyze histogram, skewness, normality test, and suitability-checked distribution fits.",
            purpose="Assess whether a numeric variable is normal, skewed, uniform, exponential, or Poisson.",
            supported_questions=["distribution", "normal", "skewed", "histogram", "shape", "bell curve"],
            supported_variable_types=["numeric_measurement"],
            min_sample_size=8,
            required_columns={"column": "numeric"},
            assumptions=["At least 8 non-missing numeric observations."],
            parameters=[
                BlueprintParameter("column", "column", required=True),
                BlueprintParameter("alpha", "float", required=False, default=0.05),
            ],
            execution_function_name="analyze_distribution",
            execution_fn=analyze_distribution,
            interpretation_guidance="State shape and normality test outcome; never claim an exact theoretical fit without evidence.",
        ),
        BlueprintSpec(
            blueprint_id="outlier_detection",
            name="Statistical Outlier Detection",
            version="1.0.0",
            category="outliers",
            description="Detect extreme observations using Tukey IQR, Modified Z-score, or Z-score.",
            purpose="Identify outlier candidates in a numeric column without deleting source data.",
            supported_questions=["outliers", "anomalies", "extreme values", "unusual values", "spikes"],
            supported_variable_types=["numeric_measurement"],
            min_sample_size=4,
            required_columns={"column": "numeric"},
            parameters=[
                BlueprintParameter("column", "column", required=True),
                BlueprintParameter("method", "str", required=False, default="iqr", allowed_values=("iqr", "modified_z", "z_score")),
            ],
            execution_function_name="detect_outliers",
            execution_fn=detect_outliers,
            interpretation_guidance="Clarify that statistical outliers are candidates for investigation, not automatic errors.",
        ),
        BlueprintSpec(
            blueprint_id="bivariate_correlation",
            name="Bivariate Correlation Analysis",
            version="1.0.0",
            category="correlation",
            description="Compute Pearson, Spearman, or Kendall correlation between two numeric variables.",
            purpose="Measure the strength and direction of association between two numeric columns.",
            supported_questions=["correlation", "relationship", "related", "associated", "affect", "impact", "correlate"],
            supported_variable_types=["numeric_measurement"],
            min_sample_size=3,
            required_columns={"col_x": "numeric", "col_y": "numeric"},
            assumptions=["Correlation does not imply causation."],
            parameters=[
                BlueprintParameter("col_x", "column", required=True),
                BlueprintParameter("col_y", "column", required=True),
                BlueprintParameter("method", "str", required=False, default="pearson", allowed_values=("pearson", "spearman", "kendall")),
            ],
            execution_function_name="compute_correlation",
            execution_fn=compute_correlation,
            interpretation_guidance="Report coefficient, p-value, direction, and explicitly note correlation != causation.",
        ),
        BlueprintSpec(
            blueprint_id="correlation_matrix",
            name="Multi-Column Correlation Matrix",
            version="1.0.0",
            category="correlation",
            description="Compute pairwise correlations across multiple numeric columns, excluding identifiers.",
            purpose="Find the strongest linear or monotonic relationships across numeric measurements.",
            supported_questions=["factors", "drivers", "all correlations", "correlation matrix", "what relates"],
            supported_variable_types=["numeric_measurement"],
            min_sample_size=3,
            required_columns={"columns": "numeric"},
            parameters=[
                BlueprintParameter("columns", "column_list", required=True),
                BlueprintParameter("method", "str", required=False, default="pearson", allowed_values=("pearson", "spearman", "kendall")),
            ],
            execution_function_name="compute_correlation_matrix",
            execution_fn=compute_correlation_matrix,
            interpretation_guidance="Highlight top correlated pairs and warn against causal claims.",
        ),
        BlueprintSpec(
            blueprint_id="group_comparison",
            name="Group Comparison (t-test / Welch / ANOVA)",
            version="1.0.0",
            category="hypothesis_testing",
            description="Compare a numeric variable across 2 or more groups with assumption checks and non-parametric fallback.",
            purpose="Test whether group means/distributions differ significantly across categories.",
            supported_questions=["compare", "difference between groups", "spending differently", "regions", "by category", "group"],
            supported_variable_types=["numeric_measurement", "categorical"],
            min_sample_size=6,
            required_columns={"value_col": "numeric", "group_col": "categorical"},
            parameters=[
                BlueprintParameter("value_col", "column", required=True),
                BlueprintParameter("group_col", "column", required=True),
                BlueprintParameter("alpha", "float", required=False, default=0.05),
            ],
            execution_function_name="compare_groups",
            execution_fn=compare_groups,
            interpretation_guidance="Report group means, test statistic, p-value, effect size, and non-parametric check.",
        ),
        BlueprintSpec(
            blueprint_id="one_sample_t_test",
            name="One-Sample t-Test",
            version="1.0.0",
            category="hypothesis_testing",
            description="Test whether a sample mean differs significantly from a hypothesized population value.",
            purpose="Compare a numeric column's mean against a target benchmark.",
            supported_questions=["different from", "benchmark", "target mean", "one sample t test"],
            min_sample_size=3,
            required_columns={"column": "numeric"},
            parameters=[
                BlueprintParameter("column", "column", required=True),
                BlueprintParameter("popmean", "float", required=True),
                BlueprintParameter("alpha", "float", required=False, default=0.05),
            ],
            execution_function_name="run_one_sample_t_test",
            execution_fn=run_one_sample_t_test,
        ),
        BlueprintSpec(
            blueprint_id="paired_t_test",
            name="Paired-Samples t-Test",
            version="1.0.0",
            category="hypothesis_testing",
            description="Compare two paired numeric measurements on the same observations.",
            purpose="Test whether the mean difference between two paired columns is zero.",
            supported_questions=["before and after", "paired", "change between"],
            min_sample_size=3,
            required_columns={"col_before": "numeric", "col_after": "numeric"},
            parameters=[
                BlueprintParameter("col_before", "column", required=True),
                BlueprintParameter("col_after", "column", required=True),
                BlueprintParameter("alpha", "float", required=False, default=0.05),
            ],
            execution_function_name="run_paired_t_test",
            execution_fn=run_paired_t_test,
        ),
        BlueprintSpec(
            blueprint_id="chi_square_independence",
            name="Chi-Square Test & Cross-Tabulation",
            version="1.0.0",
            category="hypothesis_testing",
            description="Test independence between two categorical variables using Chi-square and Cramér's V.",
            purpose="Determine whether two categorical attributes are associated.",
            supported_questions=["categorical relationship", "crosstab", "chi square", "association between categories"],
            min_sample_size=5,
            required_columns={"col_x": "categorical", "col_y": "categorical"},
            parameters=[
                BlueprintParameter("col_x", "column", required=True),
                BlueprintParameter("col_y", "column", required=True),
            ],
            execution_function_name="analyze_crosstab",
            execution_fn=analyze_crosstab,
        ),
        BlueprintSpec(
            blueprint_id="linear_regression",
            name="Linear Regression (Simple / Multiple OLS)",
            version="1.0.0",
            category="regression",
            description="Fit OLS linear regression with R-squared, RMSE, coefficients, p-values, and VIF checks.",
            purpose="Model a continuous target variable from one or more numeric predictors.",
            supported_questions=["predict", "regression", "drivers of", "explain variance", "linear model"],
            min_sample_size=10,
            required_columns={"target_col": "numeric", "predictor_cols": "numeric"},
            parameters=[
                BlueprintParameter("target_col", "column", required=True),
                BlueprintParameter("predictor_cols", "column_list", required=True),
            ],
            execution_function_name="run_linear_regression",
            execution_fn=run_linear_regression,
            interpretation_guidance="Report R-squared, significant predictors, VIF warnings, and leakage cautions.",
        ),
        BlueprintSpec(
            blueprint_id="logistic_regression",
            name="Binary Logistic Regression",
            version="1.0.0",
            category="regression",
            description="Fit binary logistic regression with accuracy, ROC-AUC, and odds ratios.",
            purpose="Model a binary outcome variable from numeric predictors.",
            supported_questions=["classification", "churn", "probability of", "logistic regression", "binary outcome"],
            min_sample_size=10,
            required_columns={"target_col": "categorical", "predictor_cols": "numeric"},
            parameters=[
                BlueprintParameter("target_col", "column", required=True),
                BlueprintParameter("predictor_cols", "column_list", required=True),
            ],
            execution_function_name="run_logistic_regression",
            execution_fn=run_logistic_regression,
        ),
        BlueprintSpec(
            blueprint_id="empirical_probability",
            name="Empirical Event Probability",
            version="1.0.0",
            category="probability",
            description="Calculate empirical probability P(column <op> value).",
            purpose="Estimate the observed probability of an event in the dataset.",
            supported_questions=["probability", "chance", "likelihood", "how likely", "percentage of rows"],
            min_sample_size=1,
            required_columns={"column": "any"},
            parameters=[
                BlueprintParameter("column", "column", required=True),
                BlueprintParameter("operator", "str", required=True, allowed_values=("==", "!=", ">", ">=", "<", "<=")),
                BlueprintParameter("value", "str", required=True),
            ],
            execution_function_name="compute_empirical_probability",
            execution_fn=compute_empirical_probability,
        ),
        BlueprintSpec(
            blueprint_id="conditional_probability",
            name="Conditional Probability",
            version="1.0.0",
            category="probability",
            description="Calculate empirical conditional probability P(target=val | given=val).",
            purpose="Estimate the probability of an outcome given a specific condition.",
            supported_questions=["given that", "conditional probability", "among", "if"],
            min_sample_size=1,
            required_columns={"target_col": "any", "given_col": "any"},
            parameters=[
                BlueprintParameter("target_col", "column", required=True),
                BlueprintParameter("target_val", "str", required=True),
                BlueprintParameter("given_col", "column", required=True),
                BlueprintParameter("given_val", "str", required=True),
            ],
            execution_function_name="compute_conditional_probability",
            execution_fn=compute_conditional_probability,
        ),
        BlueprintSpec(
            blueprint_id="distribution_probability",
            name="Theoretical Distribution Probability",
            version="1.0.0",
            category="probability",
            description="Compute CDF or survival probability for normal, uniform, exponential, poisson, or binomial distributions.",
            purpose="Calculate theoretical probability P(X <= x) or P(X > x) given distribution parameters.",
            supported_questions=["normal probability", "cdf", "theoretical probability", "poisson probability", "binomial probability"],
            min_sample_size=0,
            required_columns={},
            parameters=[
                BlueprintParameter("distribution", "str", required=True, allowed_values=("normal", "uniform", "exponential", "poisson", "binomial")),
                BlueprintParameter("x", "float", required=True),
                BlueprintParameter("params", "dict", required=True),
                BlueprintParameter("tail", "str", required=False, default="less_equal", allowed_values=("less_equal", "greater")),
            ],
            execution_function_name="compute_distribution_probability",
            execution_fn=compute_distribution_probability,
        ),
        BlueprintSpec(
            blueprint_id="time_series_trend",
            name="Time-Series Trend Analysis",
            version="1.0.0",
            category="time_series",
            description="Analyze temporal trend, linear slope per day, Spearman monotonic trend, and period change over a datetime column.",
            purpose="Measure how a numeric variable changes over time.",
            supported_questions=["trend", "over time", "time series", "monthly", "daily", "yearly", "over period"],
            supported_variable_types=["datetime", "numeric_measurement"],
            min_sample_size=4,
            required_columns={"date_col": "datetime", "value_col": "numeric"},
            parameters=[
                BlueprintParameter("date_col", "column", required=True),
                BlueprintParameter("value_col", "column", required=True),
            ],
            execution_function_name="analyze_time_series_trend",
            execution_fn=analyze_time_series_trend,
            interpretation_guidance="Report date range, trend direction, slope per day, R-squared, and p-value.",
        ),
    ]


_DEFAULT_REGISTRY: BlueprintRegistry | None = None


def get_default_registry() -> BlueprintRegistry:
    """Return the singleton default BlueprintRegistry populated with validated blueprints."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        reg = BlueprintRegistry()
        for spec in _build_builtin_blueprints():
            reg.register(spec)
        _DEFAULT_REGISTRY = reg
    return _DEFAULT_REGISTRY
