"""Headless Matplotlib Plot Generator."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ai_csv_data_analyst.statistics.statistical_validation import extract_clean_numeric


def generate_plot(
    df: pd.DataFrame,
    chart_type: str,
    col_x: str,
    output_path: str | Path,
    col_y: str | None = None,
    title: str | None = None,
) -> Path:
    """Generate a clean chart saved to `output_path` without mutating source data."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    try:
        if chart_type == "histogram":
            vals = extract_clean_numeric(df, col_x).values
            ax.hist(vals, bins="auto", edgecolor="black", alpha=0.75)
            ax.set_xlabel(col_x)
            ax.set_ylabel("Frequency")
        elif chart_type == "bar":
            counts = df[col_x].dropna().astype(str).value_counts().head(15)
            ax.bar(counts.index.tolist(), counts.values.tolist(), alpha=0.8)
            ax.set_xlabel(col_x)
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=30)
        elif chart_type == "scatter" and col_y:
            x = pd.to_numeric(df[col_x], errors="coerce")
            y = pd.to_numeric(df[col_y], errors="coerce")
            mask = x.notna() & y.notna()
            ax.scatter(x[mask], y[mask], alpha=0.65)
            ax.set_xlabel(col_x)
            ax.set_ylabel(col_y)
        elif chart_type == "line" and col_y:
            x_dt = pd.to_datetime(df[col_x], errors="coerce", format="mixed")
            y = pd.to_numeric(df[col_y], errors="coerce")
            mask = x_dt.notna() & y.notna()
            if mask.any():
                plot_df = pd.DataFrame({"x": x_dt[mask], "y": y[mask]}).sort_values("x")
                ax.plot(plot_df["x"], plot_df["y"], marker="o", linewidth=1.5, markersize=3)
                ax.tick_params(axis="x", rotation=30)
            else:
                x_num = pd.to_numeric(df[col_x], errors="coerce")
                mask2 = x_num.notna() & y.notna()
                plot_df = pd.DataFrame({"x": x_num[mask2], "y": y[mask2]}).sort_values("x")
                ax.plot(plot_df["x"], plot_df["y"], marker="o", linewidth=1.5, markersize=3)
            ax.set_xlabel(col_x)
            ax.set_ylabel(col_y)
        elif chart_type == "box":
            if col_y and col_x in df.columns and col_y in df.columns:
                # Grouped boxplot: col_x is category, col_y is numeric
                y_num = pd.to_numeric(df[col_y], errors="coerce")
                cats = df[col_x].astype(str)
                top_cats = cats[y_num.notna()].value_counts().head(10).index.tolist()
                grouped_vals = [y_num[(cats == c) & y_num.notna()].values for c in top_cats]
                if grouped_vals:
                    ax.boxplot(grouped_vals, tick_labels=top_cats, vert=True)
                    ax.set_xlabel(col_x)
                    ax.set_ylabel(col_y)
                    ax.tick_params(axis="x", rotation=30)
            else:
                vals = extract_clean_numeric(df, col_x).values
                ax.boxplot(vals, vert=True)
                ax.set_ylabel(col_x)
        else:
            counts = df[col_x].dropna().astype(str).value_counts().head(15)
            ax.bar(counts.index.tolist(), counts.values.tolist())

        ax.set_title(title or f"{chart_type.title()}: {col_x}" + (f" vs {col_y}" if col_y else ""))
        fig.tight_layout()
        fig.savefig(out, dpi=120)
    finally:
        plt.close(fig)

    return out
