"""Milestone 9 Regression Tests: Planner, Validation, Safety, Visualization, and New Blueprints."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from ai_csv_data_analyst.blueprints import get_default_registry
from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.config import AnalystConfig, CacheConfig, ExecutionConfig
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus, ValidationStatus
from ai_csv_data_analyst.intelligence import LLMResponse, interpret_question, plan_analysis
from ai_csv_data_analyst.orchestration import AnalyticalSession, execute_blueprint
from ai_csv_data_analyst.orchestration.result_validator import validate_analysis_result
from ai_csv_data_analyst.profiling import build_compact_profile, profile_dataset
from ai_csv_data_analyst.visualization import generate_plot


def test_deterministic_routing_and_abstention(tmp_path: Path) -> None:
    p = tmp_path / "sales_ts.csv"
    rows = ["date,region,channel,revenue,cost"] + [
        f"2025-01-{i+1:02d},{'North' if i%2 else 'South'},{'Online' if i%3 else 'Retail'},{100 + i*15},{40 + i*5}"
        for i in range(20)
    ]
    p.write_text("\n".join(rows), encoding="utf-8")

    cfg = AnalystConfig(
        execution=ExecutionConfig(artifact_dir=tmp_path / "artifacts"),
        cache=CacheConfig(persist_history=True, history_path=tmp_path / "history.jsonl"),
    )
    session = AnalyticalSession(config=cfg).load(p)

    # 1. Two-numeric comparison -> bivariate_correlation
    r_num = session.ask("Compare revenue and cost.", use_llm=False)
    assert r_num["analyses"][0]["blueprint_id"] == "bivariate_correlation"
    assert len(r_num["visualizations"]) == 1
    assert Path(r_num["visualizations"][0]["path"]).exists()

    # 2. Categorical association -> chi_square_independence
    r_cat = session.ask("Determine whether region and channel are associated.", use_llm=False)
    assert r_cat["analyses"][0]["blueprint_id"] == "chi_square_independence"

    # 3. Unusual observations -> outlier_detection
    r_out = session.ask("Identify unusual observations in revenue.", use_llm=False)
    assert r_out["analyses"][0]["blueprint_id"] == "outlier_detection"

    # 4. Datetime trend -> time_series_trend + line chart
    r_ts = session.ask("Analyse revenue trends over date.", use_llm=False)
    assert r_ts["analyses"][0]["blueprint_id"] == "time_series_trend"
    assert r_ts["analyses"][0]["outputs"]["trend_direction"] == "increasing"
    assert r_ts["visualizations"][0]["chart_type"] == "line"

    # 5. Ambiguous -> request_information with clarification
    r_amb = session.ask("What is interesting here?", use_llm=False)
    assert r_amb["plan"]["decision"] == "request_information"
    assert r_amb["explanation"]["needs_clarification"] is True

    # 6. Unsupported -> abstain
    r_unsup = session.ask("What is the customer's favorite color and blood type?", use_llm=False)
    assert r_unsup["plan"]["decision"] == "abstain"
    assert r_unsup["explanation"]["abstained"] is True

    # 7. Persisted history file exists
    assert (tmp_path / "history.jsonl").exists()


def test_slm_empty_request_information_falls_back(tmp_path: Path) -> None:
    p = tmp_path / "fb.csv"
    rows = ["spend,region"] + [f"{50+i},{'North' if i%2 else 'South'}" for i in range(15)]
    p.write_text("\n".join(rows), encoding="utf-8")

    compact = build_compact_profile(profile_dataset(p))
    reg = get_default_registry()
    mock_client = MagicMock()
    mock_client.chat_json.return_value = LLMResponse(
        content='{"decision":"request_information","blueprint_id":null,"parameters":{},"rationale":"missing"}',
        model="mock",
    )
    interp = interpret_question("Compare spend across region", compact, llm_client=None, use_llm=False)
    plan = plan_analysis(interp, compact, reg, llm_client=mock_client, use_llm=True)
    assert plan.decision == "recommend_analysis"
    assert plan.steps[0].blueprint_id == "group_comparison"


def test_safety_and_recursive_validation(tmp_path: Path) -> None:
    p = tmp_path / "safe.csv"
    rows = ["y,x,c"] + [f"{10+i*2},{i},5.0" for i in range(15)]
    p.write_text("\n".join(rows), encoding="utf-8")

    session = AnalyticalSession().load(p)
    reg = session.registry
    df = session.ingestion.dataframe
    prof = session.profile

    # Target leakage blocked
    r1 = execute_blueprint("linear_regression", {"target_col": "y", "predictor_cols": ["y", "x"]}, df, prof, "d1", reg)
    assert r1.status == ExecutionStatus.FAILED

    # String instead of list blocked
    r2 = execute_blueprint("linear_regression", {"target_col": "y", "predictor_cols": "x"}, df, prof, "d1", reg)
    assert r2.status == ExecutionStatus.FAILED

    # Non-numeric threshold in empirical_probability blocked
    r3 = execute_blueprint("empirical_probability", {"column": "x", "operator": ">", "value": "abc"}, df, prof, "d1", reg)
    assert r3.status == ExecutionStatus.FAILED

    # Constant column in one_sample_t_test fails safely
    r4 = execute_blueprint("one_sample_t_test", {"column": "c", "popmean": 5.0}, df, prof, "d1", reg)
    assert r4.status == ExecutionStatus.FAILED

    # Distribution probability blueprint works
    r5 = execute_blueprint(
        "distribution_probability",
        {"distribution": "normal", "x": 0.0, "params": {"mean": 0.0, "std": 1.0}, "tail": "less_equal"},
        df, prof, "d1", reg,
    )
    assert r5.status == ExecutionStatus.SUCCESS
    assert abs(r5.outputs["probability"] - 0.5) < 1e-5

    # Recursive validation catches nested NaN and downgrades status to FAILED
    bad_res = AnalysisResult(
        analysis_id="bad1",
        procedure_name="test",
        status=ExecutionStatus.SUCCESS,
        sample_size=10,
        outputs={"nested": {"p_value": 1.5, "val": math.nan}},
    )
    validate_analysis_result(bad_res)
    assert bad_res.validation.status == ValidationStatus.INVALID
    assert bad_res.status == ExecutionStatus.FAILED


def test_line_and_grouped_box_plots(tmp_path: Path) -> None:
    df = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
        "cat": ["A", "A", "B", "B"],
        "val": [10.0, 20.0, 15.0, 25.0],
    })
    line_png = generate_plot(df, "line", "date", tmp_path / "line.png", col_y="val")
    box_png = generate_plot(df, "box", "cat", tmp_path / "box.png", col_y="val")
    assert line_png.exists() and line_png.stat().st_size > 0
    assert box_png.exists() and box_png.stat().st_size > 0
