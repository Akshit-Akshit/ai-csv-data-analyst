"""End-to-end integration tests for AnalyticalSession, caching, visualization, and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ai_csv_data_analyst import AnalyticalSession, analyze_csv
from ai_csv_data_analyst.visualization import generate_plot, select_chart_type


def test_end_to_end_session_and_caching(tmp_path: Path) -> None:
    p = tmp_path / "retail.csv"
    rows = ["region,spend,orders"] + [
        f"{'North' if i % 2 else 'South'},{100 + i * 10},{i + 1}" for i in range(20)
    ]
    p.write_text("\n".join(rows), encoding="utf-8")

    session = AnalyticalSession().load(p)
    report1 = session.ask("Are customers from different regions spending differently?", use_llm=False)
    assert report1["analyses"][0]["blueprint_id"] == "group_comparison"
    assert report1["analyses"][0]["validation"]["status"] in ("valid", "valid_with_warnings")

    # Second identical query should hit ResultCache
    report2 = session.ask("Are customers from different regions spending differently?", use_llm=False)
    assert report2["execution_metrics"]["cache_hits"] >= 1
    assert len(session.history.list_entries()) == 2


def test_visualization_generation(tmp_path: Path) -> None:
    p = tmp_path / "viz.csv"
    p.write_text("x,y\n1,2\n2,4\n3,6\n4,8\n", encoding="utf-8")
    session = AnalyticalSession().load(p)
    ctype = select_chart_type("numeric_measurement", "numeric_measurement")
    assert ctype == "scatter"
    out_png = generate_plot(session.ingestion.dataframe, ctype, "x", tmp_path / "plot.png", col_y="y")
    assert out_png.exists() and out_png.stat().st_size > 0


def test_demo_amazon_csv_and_cli_ask() -> None:
    demo = Path(__file__).resolve().parents[2] / "demo_data" / "amazon_extracted" / "amazon.csv"
    if not demo.exists():
        return
    report = analyze_csv(demo, "What is the summary of rating?", use_llm=False)
    assert report["quality_summary"]["overall_score"] > 0

    proc = subprocess.run(
        [sys.executable, "-m", "ai_csv_data_analyst", str(demo), "--ask", "Summarize rating", "--no-llm", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "analyses" in proc.stdout
