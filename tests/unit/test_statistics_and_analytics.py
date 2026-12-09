"""Statistical correctness tests verified against SciPy/NumPy/Statsmodels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ai_csv_data_analyst.analytics import (
    compare_groups,
    compute_conditional_probability,
    compute_empirical_probability,
    detect_outliers,
    run_independent_t_test,
    run_linear_regression,
    run_logistic_regression,
    run_one_sample_t_test,
    run_one_way_anova,
    run_paired_t_test,
)
from ai_csv_data_analyst.core.schemas import ExecutionStatus
from ai_csv_data_analyst.statistics import (
    analyze_distribution,
    compute_categorical_association,
    compute_correlation,
    compute_descriptive_statistics,
    compute_frequency_analysis,
)


def test_descriptive_stats_matches_numpy_scipy() -> None:
    vals = [10.0, 12.0, 15.0, 18.0, 20.0, 22.0, 25.0, 30.0]
    df = pd.DataFrame({"x": vals})
    res = compute_descriptive_statistics(df, "x")
    assert res.status == ExecutionStatus.SUCCESS
    assert res.outputs["mean"] == pytest.approx(np.mean(vals), abs=1e-5)
    assert res.outputs["median"] == pytest.approx(np.median(vals), abs=1e-5)
    assert res.outputs["sample_std_dev"] == pytest.approx(np.std(vals, ddof=1), abs=1e-5)
    assert res.outputs["skewness"] == pytest.approx(stats.skew(vals, bias=False), abs=1e-5)


def test_frequency_and_distribution_analysis() -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "cat": ["A"] * 12 + ["B"] * 6 + ["C"] * 2,
        "norm_col": rng.normal(50.0, 10.0, size=20),
    })
    freq = compute_frequency_analysis(df, "cat")
    assert freq.outputs["mode"] == "A"
    assert freq.outputs["cardinality"] == 3

    dist = analyze_distribution(df, "norm_col")
    assert dist.status == ExecutionStatus.SUCCESS
    assert "normality_test" in dist.outputs
    assert len(dist.outputs["candidate_fits"]) >= 2


def test_correlations_and_categorical_association() -> None:
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5, 6, 7, 8],
        "y": [2, 4, 6, 8, 10, 12, 14, 16],
        "c1": ["a", "a", "b", "b", "a", "a", "b", "b"],
        "c2": ["x", "x", "y", "y", "x", "x", "y", "y"],
    })
    p_res = compute_correlation(df, "x", "y", method="pearson")
    assert p_res.outputs["correlation"] == pytest.approx(1.0, abs=1e-5)
    s_res = compute_correlation(df, "x", "y", method="spearman")
    assert s_res.outputs["correlation"] == pytest.approx(1.0, abs=1e-5)
    cat_res = compute_categorical_association(df, "c1", "c2")
    assert cat_res.outputs["cramers_v"] == pytest.approx(1.0, abs=1e-4)


def test_outliers_and_probability() -> None:
    df = pd.DataFrame({
        "val": [10, 11, 12, 11, 10, 12, 11, 10, 100],
        "grp": ["A", "A", "A", "A", "B", "B", "B", "B", "B"],
    })
    out_iqr = detect_outliers(df, "val", method="iqr")
    assert out_iqr.outputs["outlier_count"] == 1
    out_mz = detect_outliers(df, "val", method="modified_z")
    assert out_mz.outputs["outlier_count"] == 1

    ep = compute_empirical_probability(df, "val", ">", 50)
    assert ep.outputs["probability"] == pytest.approx(1 / 9, abs=1e-5)
    cp = compute_conditional_probability(df, "grp", "B", "val", "100")
    assert cp.outputs["probability"] == pytest.approx(1.0, abs=1e-5)


def test_hypothesis_tests_and_group_comparison() -> None:
    df = pd.DataFrame({
        "score": [10, 12, 11, 13, 12, 30, 32, 31, 33, 34],
        "grp2": ["A"] * 5 + ["B"] * 5,
        "before": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        "after": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    })
    t1 = run_one_sample_t_test(df, "score", popmean=20.0)
    assert t1.status == ExecutionStatus.SUCCESS

    t2 = run_independent_t_test(df, "score", "grp2")
    assert t2.outputs["reject_null"] is True

    tp = run_paired_t_test(df, "before", "after")
    assert tp.outputs["mean_difference"] == pytest.approx(-2.0, abs=1e-5)

    df3 = pd.DataFrame({
        "val": [1, 2, 3, 10, 11, 12, 20, 21, 22],
        "grp": ["A"] * 3 + ["B"] * 3 + ["C"] * 3,
    })
    anova = run_one_way_anova(df3, "val", "grp")
    assert anova.outputs["reject_null"] is True
    gc = compare_groups(df3, "val", "grp")
    assert gc.procedure_name == "one_way_anova"


def test_linear_and_logistic_regression_with_leakage_warning() -> None:
    df = pd.DataFrame({
        "subtotal": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        "tax": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        "total_amount": [11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132],
        "churned": ["no", "no", "no", "no", "no", "no", "yes", "yes", "yes", "yes", "yes", "yes"],
    })
    ols = run_linear_regression(df, "total_amount", ["subtotal"])
    assert ols.outputs["r_squared"] == pytest.approx(1.0, abs=1e-5)
    assert any("leakage" in w.lower() for w in ols.warnings)

    logit = run_logistic_regression(df, "churned", ["subtotal"])
    assert logit.outputs["accuracy"] >= 0.9
