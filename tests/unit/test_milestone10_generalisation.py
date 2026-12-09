"""Milestone 10 Tests: Selective SLM Invocation, Date Resolution, Regression Eval, Quality & Reporting."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from ai_csv_data_analyst.core.config import AnalystConfig, ExecutionConfig
from ai_csv_data_analyst.intelligence import LLMResponse
from ai_csv_data_analyst.orchestration import AnalyticalSession, execute_blueprint


def test_selective_slm_invocation_modes(tmp_path: Path) -> None:
    p = tmp_path / "sel.csv"
    rows = ["Revenue,Region,Channel"] + [
        f"{100 + i * 10},{'North' if i % 2 else 'South'},{'Web' if i % 3 else 'Retail'}"
        for i in range(25)
    ]
    p.write_text("\n".join(rows), encoding="utf-8")

    mock_client = MagicMock()
    mock_client.chat_json.return_value = LLMResponse(
        content='{"objective":"frequency","intent":"frequency_analysis","target_columns":["Region"],"needs_clarification":false,"clarification_question":null}',
        model="mock",
        prompt_tokens=50,
        completion_tokens=20,
    )
    cfg = AnalystConfig(execution=ExecutionConfig(selective_slm=True, artifact_dir=tmp_path / "arts"))
    session = AnalyticalSession(config=cfg, llm_client=mock_client).load(p)

    # Mode A: clear request with grounded columns -> bypasses SLM (0 calls)
    rep_a = session.ask("Compare average Revenue across Region.")
    assert rep_a["execution_metrics"]["slm_invoked"] is False
    assert rep_a["execution_metrics"]["total_tokens"] == 0
    assert "Mode A" in rep_a["execution_metrics"]["routing_reason"]
    assert rep_a["analyses"][0]["blueprint_id"] == "group_comparison"
    assert mock_client.chat_json.call_count == 0

    # Mode C: ambiguous request -> clarifies without SLM
    rep_c = session.ask("What is interesting here?")
    assert rep_c["execution_metrics"]["slm_invoked"] is False
    assert rep_c["plan"]["decision"] == "request_information"
    assert mock_client.chat_json.call_count == 0

    # Mode B: unfamiliar/indirect phrasing without explicit columns -> invokes SLM
    rep_b = session.ask("Tell me about the breakdown of territories in this table.")
    assert rep_b["execution_metrics"]["slm_invoked"] is True
    assert "Mode B" in rep_b["execution_metrics"]["routing_reason"]
    assert mock_client.chat_json.call_count >= 1


def test_date_format_clarification_and_resolution(tmp_path: Path) -> None:
    p = tmp_path / "ambig_dates.csv"
    rows = ["Period,Revenue"] + [f"01.{i+1:02d}.2020,{1000 + i * 50}" for i in range(12)]
    p.write_text("\n".join(rows), encoding="utf-8")

    session = AnalyticalSession(config=AnalystConfig(execution=ExecutionConfig(artifact_dir=tmp_path / "arts"))).load(p)
    assert "Period" in session.compact_profile.ambiguous_datetime_candidates

    # Before resolution: asks clarification instead of guessing
    rep1 = session.ask("Analyse Revenue trends over Period.", use_llm=False)
    assert rep1["plan"]["decision"] == "request_information"
    assert "%d.%m.%Y" in rep1["plan"]["clarification_message"]

    # After explicit resolution: updates profile and runs time_series_trend + line chart
    session.resolve_date_format("Period", "%d.%m.%Y")
    assert "Period" not in session.compact_profile.ambiguous_datetime_candidates
    rep2 = session.ask("Analyse Revenue trends over Period.", use_llm=False)
    assert rep2["analyses"][0]["blueprint_id"] == "time_series_trend"
    assert rep2["analyses"][0]["outputs"]["trend_direction"] == "increasing"
    assert rep2["visualizations"][0]["chart_type"] == "line"


def test_regression_predictive_evaluation_and_quality_reporting(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 60
    x1 = rng.normal(10, 2, n)
    x2 = rng.normal(5, 1, n)
    y = 3.0 * x1 - 1.5 * x2 + rng.normal(0, 0.5, n)
    target_bin = ["Yes" if v > np.median(y) else "No" for v in y]
    p = tmp_path / "reg.csv"
    pd.DataFrame({"x1": x1, "x2": x2, "y": y, "flag": target_bin}).to_csv(p, index=False)

    session = AnalyticalSession(config=AnalystConfig(execution=ExecutionConfig(artifact_dir=tmp_path / "arts"))).load(p)
    r_ols = execute_blueprint("linear_regression", {"target_col": "y", "predictor_cols": ["x1", "x2"]}, session.ingestion.dataframe, session.profile, session.ingestion.dataset_id, session.registry)
    pe = r_ols.outputs["predictive_evaluation"]
    assert pe["status"] == "evaluated"
    assert pe["cv_folds"] == 5
    assert pe["test_r_squared"] > 0.9

    r_log = execute_blueprint("logistic_regression", {"target_col": "flag", "predictor_cols": ["x1", "x2"]}, session.ingestion.dataframe, session.profile, session.ingestion.dataset_id, session.registry)
    pe_l = r_log.outputs["predictive_evaluation"]
    assert pe_l["status"] == "evaluated"
    assert "confusion_matrix" in pe_l
    assert pe_l["test_f1"] > 0.7

    # End-to-end data quality report in explanation
    rep_q = session.ask("Are there problems with my data?", use_llm=False)
    joined = " ".join(rep_q["explanation"]["key_findings"])
    assert "Overall data quality score" in joined


def test_duplicate_column_names_ingestion(tmp_path: Path) -> None:
    p = tmp_path / "dup_cols.csv"
    p.write_text("a,zero,zero,b\n1,0,0,10\n2,0,0,20\n", encoding="utf-8")
    session = AnalyticalSession().load(p)
    assert session.ingestion.row_count == 2
