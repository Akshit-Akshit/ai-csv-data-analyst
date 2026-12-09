"""Tests for Blueprint Registry, Applicability Validation, and Parameter Validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_csv_data_analyst.blueprints import (
    get_default_registry,
    match_blueprints,
    validate_blueprint_applicability,
    validate_blueprint_parameters,
)
from ai_csv_data_analyst.core.exceptions import BlueprintError, ValidationError
from ai_csv_data_analyst.ingestion import ingest_csv
from ai_csv_data_analyst.orchestration import execute_blueprint
from ai_csv_data_analyst.profiling import profile_dataset


def test_blueprint_registry_and_applicability(tmp_path: Path) -> None:
    p = tmp_path / "bp.csv"
    rows = ["id,spend,region"] + [f"{i},{100 + i * 5},{'East' if i % 2 else 'West'}" for i in range(1, 15)]
    p.write_text("\n".join(rows), encoding="utf-8")

    ing = ingest_csv(p)
    prof = profile_dataset(p)
    reg = get_default_registry()

    assert len(reg.list_ids()) >= 12
    with pytest.raises(BlueprintError):
        reg.get("nonexistent_blueprint")

    # Identifier column must be rejected for numeric descriptive stats
    spec = reg.get("descriptive_stats_numeric")
    app = validate_blueprint_applicability(spec, prof, {"column": "id"})
    assert app.applicable is False

    # Valid numeric measure must pass
    app_ok = validate_blueprint_applicability(spec, prof, {"column": "spend"})
    assert app_ok.applicable is True

    resolved = validate_blueprint_parameters(spec, {"column": "spend"})
    assert resolved["ddof"] == 1

    with pytest.raises(ValidationError):
        validate_blueprint_parameters(spec, {"column": "spend", "ddof": 99})

    res = execute_blueprint("descriptive_stats_numeric", {"column": "spend"}, ing.dataframe, prof, ing.dataset_id, reg)
    assert res.status.value == "success"
    assert res.blueprint_id == "descriptive_stats_numeric"

    matches = match_blueprints("compare spending across regions", reg.list_specs())
    assert any(m.blueprint_id == "group_comparison" for m in matches)
