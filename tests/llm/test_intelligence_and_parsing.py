"""Tests for SLM Intelligence, Structured Output Parsing, and Edge Cases (Mocked LLM)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_csv_data_analyst.blueprints import get_default_registry
from ai_csv_data_analyst.core.exceptions import LLMError
from ai_csv_data_analyst.intelligence import (
    ContextBuilder,
    LLMResponse,
    interpret_question,
    parse_json_object,
    plan_analysis,
    validate_plan_against_whitelist,
)
from ai_csv_data_analyst.profiling import build_compact_profile, profile_dataset


def test_parse_json_object_and_whitelist_guards() -> None:
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(LLMError):
        parse_json_object("not json at all")

    reg = get_default_registry()
    ok, errs = validate_plan_against_whitelist(
        {"decision": "recommend_analysis", "blueprint_id": "fake_bp", "parameters": {"column": "no_col"}},
        reg,
        {"spend", "region"},
    )
    assert ok is False
    assert len(errs) == 1

    ok2, errs2 = validate_plan_against_whitelist(
        {"decision": "recommend_analysis", "blueprint_id": "descriptive_stats_numeric", "parameters": {"column": "no_col"}},
        reg,
        {"spend", "region"},
    )
    assert ok2 is False
    assert len(errs2) == 1


def test_slm_fallback_on_invalid_blueprint_and_timeout(tmp_path: Path) -> None:
    p = tmp_path / "slm.csv"
    rows = ["spend,region"] + [f"{50+i},{'North' if i%2 else 'South'}" for i in range(15)]
    p.write_text("\n".join(rows), encoding="utf-8")

    prof = profile_dataset(p)
    compact = build_compact_profile(prof)
    reg = get_default_registry()

    # Mock LLM returning invalid blueprint -> deterministic fallback must recover
    mock_client = MagicMock()
    mock_client.chat_json.return_value = LLMResponse(
        content='{"decision":"recommend_analysis","blueprint_id":"invented_code","parameters":{"column":"spend"}}',
        model="mock",
    )
    interp = interpret_question("compare spend by region", compact, llm_client=mock_client, use_llm=True)
    plan = plan_analysis(interp, compact, reg, llm_client=mock_client, use_llm=True)
    assert plan.source == "deterministic"
    assert plan.steps[0].blueprint_id == "group_comparison"

    # Mock LLM raising timeout -> deterministic fallback must recover
    mock_client.chat_json.side_effect = LLMError("timeout")
    plan2 = plan_analysis(interp, compact, reg, llm_client=mock_client, use_llm=True)
    assert plan2.decision == "recommend_analysis"

    # Context builder never includes raw rows
    ctx_str = ContextBuilder().build_level_1_overview(compact)
    assert "spend" in ctx_str
    assert len(ctx_str) < 500
