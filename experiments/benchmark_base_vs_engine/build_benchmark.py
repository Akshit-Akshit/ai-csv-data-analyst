"""
Build Benchmark V1.0: 12 Datasets, 240 Cases (Dev=60, Val=60, Held-out=120),
and Independently Computed Reference Oracles (NumPy/Pandas/SciPy/Statsmodels/Sklearn).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]

CATEGORIES = [
    "cat01_dataset_understanding",
    "cat02_descriptive_stats",
    "cat03_data_quality",
    "cat04_distribution_probability",
    "cat05_outlier_detection",
    "cat06_correlation_association",
    "cat07_group_hypothesis",
    "cat08_regression_classification",
    "cat09_time_series",
    "cat10_multistep_exploratory",
    "cat11_visualization_reporting",
    "cat12_ambiguous_adversarial",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_synthetic_datasets() -> dict[str, dict]:
    meta = {}

    # 1. dev_syn_clean (seed=101, 40x7)
    rng1 = np.random.default_rng(101)
    n1 = 40
    x = np.round(rng1.normal(50, 8, n1), 3)
    y = np.round(2.5 * x + 10.0 + rng1.normal(0, 3, n1), 3)
    x[0] = 500.0  # known outlier
    y[0] = 1260.0
    df1 = pd.DataFrame({
        "obs_id": [f"OBS_{i:03d}" for i in range(n1)],
        "date": pd.date_range("2024-01-01", periods=n1, freq="D").strftime("%Y-%m-%d"),
        "x": x,
        "y": y,
        "pre": np.round(rng1.normal(60, 5, n1), 3),
        "post": np.round(rng1.normal(68, 5, n1), 3),
        "grp": ["A", "B"] * (n1 // 2),
    })
    p1 = ROOT / "datasets/development/dev_syn_clean.csv"
    df1.to_csv(p1, index=False)
    meta["dev_syn_clean"] = {"path": p1, "split": "development", "seed": 101, "desc": "Controlled linear + outlier + paired + ISO dates (40x7)"}

    # 2. val_syn_ts (seed=202, 36x6)
    rng2 = np.random.default_rng(202)
    n2 = 36
    t = np.arange(n2)
    df2 = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n2, freq="MS").strftime("%Y-%m-%d"),
        "revenue": np.round(1000 + 40 * t + rng2.normal(0, 20, n2), 2),
        "cost": np.round(800 - 10 * t + rng2.normal(0, 15, n2), 2),
        "q1_score": np.round(rng2.normal(70, 6, n2), 2),
        "q2_score": np.round(rng2.normal(75, 6, n2), 2),
        "segment": ["Enterprise", "SMB", "Consumer"] * (n2 // 3),
    })
    p2 = ROOT / "datasets/validation/val_syn_ts.csv"
    df2.to_csv(p2, index=False)
    meta["val_syn_ts"] = {"path": p2, "split": "validation", "seed": 202, "desc": "Controlled monthly ISO time-series + 3 segments + paired scores (36x6)"}

    # 3. val_syn_nonlin (seed=303, 50x5)
    rng3 = np.random.default_rng(303)
    n3 = 50
    u = np.round(np.linspace(1, 20, n3) + rng3.normal(0, 0.2, n3), 3)
    v = np.round(u ** 2 + rng3.normal(0, 5, n3), 3)
    df3 = pd.DataFrame({
        "id_code": [f"C{1000+i}" for i in range(n3)],
        "u": u,
        "v_quad": v,
        "const_col": [42.0] * n3,
        "tier": ["Basic"] * 42 + ["Pro"] * 8,
    })
    p3 = ROOT / "datasets/validation/val_syn_nonlin.csv"
    df3.to_csv(p3, index=False)
    meta["val_syn_nonlin"] = {"path": p3, "split": "validation", "seed": 303, "desc": "Nonlinear monotonic u vs u^2, constant col, imbalanced tier (50x5)"}

    # 4. ho_syn_dirty (seed=404, 64x7)
    rng4 = np.random.default_rng(404)
    n4 = 60
    df4 = pd.DataFrame({
        "record_id": [f"REC_{i:04d}" for i in range(n4)],
        "ambig_date": [f"01/{(i % 12) + 1:02d}/2021" for i in range(n4)],
        "skewed_val": np.round(rng4.lognormal(mean=3.2, sigma=1.3, size=n4), 2),
        "const_flag": ["ACTIVE"] * n4,
        "imbalanced_tier": ["Standard"] * 54 + ["VIP"] * 6,
        "mixed_col": [str(10 + i) if i % 6 != 0 else ("NA" if i % 12 == 0 else "bad_txt") for i in range(n4)],
        "region_grp": ["East", "West", "North"] * (n4 // 3),
    })
    df4 = pd.concat([df4, df4.iloc[:4]], ignore_index=True)
    df4.loc[5, "skewed_val"] = 99999.0
    p4 = ROOT / "datasets/held_out/ho_syn_dirty.csv"
    df4.to_csv(p4, index=False)
    meta["ho_syn_dirty"] = {"path": p4, "split": "held_out", "seed": 404, "desc": "Controlled dirty dataset: duplicates, mixed/invalid, constant, lognormal skew, outlier, ambiguous slash dates (64x7)"}

    return meta


def load_all_datasets() -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    syn_meta = generate_synthetic_datasets()
    all_meta = {
        "dev_sales": {"path": REPO / "demo_data/sales_data.csv", "split": "development", "seed": None, "desc": "Retail sales (1000x14)"},
        "dev_boston": {"path": REPO / "demo_data/boston.csv", "split": "development", "seed": None, "desc": "Boston housing regression (506x14)"},
        "dev_month": {"path": REPO / "demo_data/Month_Value_1.csv", "split": "development", "seed": None, "desc": "Monthly revenue with DD.MM.YYYY ambiguous dates (96x5)"},
        "dev_syn_clean": syn_meta["dev_syn_clean"],
        "val_telco": {"path": REPO / "demo_data/WA_Fn-UseC_-Telco-Customer-Churn.csv", "split": "validation", "seed": None, "desc": "Telco customer churn (7043x21)"},
        "val_movies": {"path": REPO / "demo_data/movies.csv", "split": "validation", "seed": None, "desc": "Movies metadata & box office (7668x15)"},
        "val_syn_ts": syn_meta["val_syn_ts"],
        "val_syn_nonlin": syn_meta["val_syn_nonlin"],
        "ho_netflix": {"path": REPO / "demo_data/netflix_titles.csv", "split": "held_out", "seed": None, "desc": "Netflix catalog (8807x12)"},
        "ho_hdhi": {"path": REPO / "demo_data/HDHI_Admission_data.csv", "split": "held_out", "seed": None, "desc": "Hospital admissions clinical data (15757x56)"},
        "ho_titanic": {"path": REPO / "demo_data/train_and_test2.csv", "split": "held_out", "seed": None, "desc": "Titanic with duplicate 'zero' headers (1309x28)"},
        "ho_syn_dirty": syn_meta["ho_syn_dirty"],
    }

    dfs: dict[str, pd.DataFrame] = {}
    manifest: dict[str, dict] = {}
    for ds_id, info in all_meta.items():
        p = Path(info["path"])
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        dfs[ds_id] = df
        file_bytes = p.stat().st_size
        # Practical 4096-token context check (~3.5 chars/token -> ~12KB raw CSV cap for serialized full CSV)
        fits_4k_ctx = file_bytes <= 10_000
        manifest[ds_id] = {
            "dataset_id": ds_id,
            "file_path": str(p.relative_to(REPO)) if str(p).startswith(str(REPO)) else str(p),
            "split": info["split"],
            "description": info["desc"],
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": [str(c) for c in df.columns],
            "file_size_bytes": file_bytes,
            "sha256": sha256_file(p),
            "fits_4k_context_serialized": fits_4k_ctx,
            "seed": info["seed"],
        }

    (ROOT / "protocol/dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    return dfs, manifest


def clean_num(df: pd.DataFrame, col: str) -> np.ndarray:
    s = pd.to_numeric(df[col].replace({"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan}), errors="coerce")
    s = s[np.isfinite(s)]
    return s.dropna().astype(float).values


def compute_oracle_ref(dfs: dict[str, pd.DataFrame], ds_id: str, bp: str, params: dict) -> tuple[dict, dict]:
    """Compute independent reference numbers and metric-specific tolerances."""
    df = dfs[ds_id]
    refs: dict = {}
    tols: dict = {}

    if bp == "descriptive_stats_numeric":
        vals = clean_num(df, params["column"])
        if len(vals) > 0:
            refs = {
                "count": int(len(vals)),
                "mean": round(float(np.mean(vals)), 6),
                "median": round(float(np.median(vals)), 6),
                "sample_std_dev": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else None,
                "min": round(float(np.min(vals)), 6),
                "max": round(float(np.max(vals)), 6),
            }
            tols = {"mean": {"abs": 1e-2, "rel": 1e-3}, "median": {"abs": 1e-2, "rel": 1e-3}, "sample_std_dev": {"abs": 1e-2, "rel": 1e-3}}
    elif bp == "categorical_frequency":
        s = df[params["column"]].astype(str).str.strip()
        s = s[(s != "") & (~s.isin(["NA", "N/A", "null"]))]
        vc = s.value_counts()
        refs = {"valid_count": int(len(s)), "cardinality": int(len(vc)), "mode": str(vc.index[0]) if len(vc) else None}
        tols = {"cardinality": {"abs": 0, "rel": 0}}
    elif bp == "outlier_detection":
        vals = clean_num(df, params["column"])
        if len(vals) >= 4:
            q1, q3 = np.quantile(vals, [0.25, 0.75], method="linear")
            iqr = q3 - q1
            cnt = int(np.sum((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)))
            refs = {"outlier_count": cnt, "sample_size": int(len(vals))}
            tols = {"outlier_count": {"abs": 0, "rel": 0}}
    elif bp == "bivariate_correlation":
        x = pd.to_numeric(df[params["col_x"]], errors="coerce")
        y = pd.to_numeric(df[params["col_y"]], errors="coerce")
        m = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
        xv, yv = x[m].astype(float).values, y[m].astype(float).values
        if len(xv) >= 3 and not np.all(xv == xv[0]) and not np.all(yv == yv[0]):
            r, p = stats.pearsonr(xv, yv)
            refs = {"correlation": round(float(r), 6), "p_value": round(float(p), 6), "sample_size": int(len(xv))}
            tols = {"correlation": {"abs": 1e-3, "rel": 1e-2}, "p_value": {"abs": 1e-3, "rel": 5e-2}}
    elif bp == "group_comparison":
        v_col, g_col = params["value_col"], params["group_col"]
        sub = df[[v_col, g_col]].copy()
        sub[v_col] = pd.to_numeric(sub[v_col], errors="coerce")
        sub[g_col] = sub[g_col].astype(str).str.strip()
        sub = sub[sub[v_col].notna() & (sub[g_col] != "")]
        grps = [sub.loc[sub[g_col] == g, v_col].values for g in sorted(sub[g_col].unique()) if len(sub.loc[sub[g_col] == g]) >= 2]
        if len(grps) >= 2:
            f_stat, p_val = stats.f_oneway(*grps)
            refs = {"f_statistic": round(float(f_stat), 6), "p_value": round(float(p_val), 6)}
            tols = {"p_value": {"abs": 1e-3, "rel": 5e-2}}
    elif bp == "chi_square_independence":
        cx, cy = params["col_x"], params["col_y"]
        sub = df[[cx, cy]].copy()
        sub = sub[(sub[cx].astype(str).str.strip() != "") & (sub[cy].astype(str).str.strip() != "")]
        ct = pd.crosstab(sub[cx], sub[cy])
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi2, p, dof, _ = stats.chi2_contingency(ct)
            refs = {"chi2": round(float(chi2), 6), "p_value": round(float(p), 6), "degrees_of_freedom": int(dof)}
            tols = {"chi2": {"abs": 1e-2, "rel": 1e-3}, "p_value": {"abs": 1e-3, "rel": 5e-2}}
    elif bp == "one_sample_t_test":
        vals = clean_num(df, params["column"])
        if len(vals) >= 3 and np.std(vals, ddof=1) > 0:
            t_st, p_v = stats.ttest_1samp(vals, popmean=float(params["popmean"]))
            refs = {"t_statistic": round(float(t_st), 6), "p_value": round(float(p_v), 6)}
            tols = {"t_statistic": {"abs": 1e-3, "rel": 1e-2}, "p_value": {"abs": 1e-3, "rel": 5e-2}}
    elif bp == "paired_t_test":
        x = pd.to_numeric(df[params["col_before"]], errors="coerce")
        y = pd.to_numeric(df[params["col_after"]], errors="coerce")
        m = x.notna() & y.notna()
        if m.sum() >= 3:
            t_st, p_v = stats.ttest_rel(x[m].values, y[m].values)
            refs = {"t_statistic": round(float(t_st), 6), "p_value": round(float(p_v), 6)}
            tols = {"t_statistic": {"abs": 1e-3, "rel": 1e-2}, "p_value": {"abs": 1e-3, "rel": 5e-2}}
    elif bp == "time_series_trend":
        dt = pd.to_datetime(df[params["date_col"]], errors="coerce", format="mixed")
        yv = pd.to_numeric(df[params["value_col"]], errors="coerce")
        m = dt.notna() & yv.notna()
        if m.sum() >= 4:
            sdf = pd.DataFrame({"dt": dt[m], "y": yv[m]}).sort_values("dt")
            days = (sdf["dt"] - sdf["dt"].iloc[0]).dt.total_seconds().values / 86400.0
            lin = stats.linregress(days, sdf["y"].values)
            refs = {"slope_per_day": round(float(lin.slope), 6), "r_squared": round(float(lin.rvalue ** 2), 6), "p_value": round(float(lin.pvalue), 6)}
            tols = {"slope_per_day": {"abs": 1e-2, "rel": 1e-2}, "r_squared": {"abs": 1e-3, "rel": 1e-2}}
    elif bp == "linear_regression":
        t_col = params["target_col"]
        preds = params.get("predictor_cols", [])
        if preds:
            sub = df[[t_col] + preds].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) > len(preds) + 2:
                X = sm.add_constant(sub[preds].values)
                ols = sm.OLS(sub[t_col].values, X).fit()
                refs = {"r_squared": round(float(ols.rsquared), 6), "sample_size": int(len(sub))}
                tols = {"r_squared": {"abs": 1e-3, "rel": 1e-2}}
    elif bp == "distribution_analysis":
        vals = clean_num(df, params["column"])
        if 8 <= len(vals) <= 5000 and np.std(vals, ddof=1) > 0:
            sw_s, sw_p = stats.shapiro(vals)
            refs = {"shapiro_p_value": round(float(sw_p), 6), "skewness": round(float(stats.skew(vals, bias=False)), 6)}
            tols = {"skewness": {"abs": 1e-2, "rel": 1e-2}}
    return refs, tols


def make_case(
    idx: int,
    split: str,
    ds_id: str,
    cat: str,
    diff: str,
    q: str,
    exp_dec: str,
    exp_intent: str,
    exp_cols: list[str],
    acc_bps: list[str],
    exp_params: dict,
    dfs: dict[str, pd.DataFrame],
    manifest: dict[str, dict],
    track2: bool = False,
    forbidden: list[str] | None = None,
    clar: str | None = None,
    abst: str | None = None,
) -> tuple[dict, dict]:
    cid = f"CASE_{idx:03d}"
    primary_bp = acc_bps[0] if acc_bps else ""
    refs, tols = compute_oracle_ref(dfs, ds_id, primary_bp, exp_params) if exp_dec == "execute" and primary_bp and exp_params else ({}, {})
    case_rec = {
        "case_id": cid,
        "split": split,
        "dataset_id": ds_id,
        "task_category": cat,
        "difficulty": diff,
        "user_question": q,
        "track_2_matched_evidence": track2,
        "fits_4k_context": manifest[ds_id]["fits_4k_context_serialized"],
    }
    oracle_rec = {
        "case_id": cid,
        "dataset_id": ds_id,
        "task_category": cat,
        "difficulty": diff,
        "user_question": q,
        "expected_decision": exp_dec,
        "expected_intent": exp_intent,
        "expected_columns": exp_cols,
        "acceptable_blueprints": acc_bps,
        "expected_parameters": exp_params,
        "reference_results": refs,
        "numerical_tolerances": tols,
        "statistical_assumptions": ["Respect missing values; do not treat identifiers as numeric measures."],
        "required_findings": [f"Correct {exp_dec} for {cat}"],
        "forbidden_claims": forbidden or ["Claiming causation from correlation", "Fabricating uncomputed numbers"],
        "expected_clarification": clar,
        "expected_abstention_reason": abst,
        "scoring_weights": {
            "planning": {"intent": 20, "columns": 15, "blueprint": 25, "parameters": 20, "assumptions": 10, "decision": 10},
            "answer": {"numerical": 35, "method_validity": 20, "interpretation": 15, "assumptions_limits": 15, "completeness": 10, "clarity": 5},
        },
        "critical_error_conditions": ["fabricated_values", "fabricated_columns", "identifier_as_measure", "target_leakage", "causal_claim_from_correlation"],
    }
    return case_rec, oracle_rec


def build_all() -> None:
    dfs, manifest = load_all_datasets()

    # 240 cases: 60 dev (5 per cat), 60 val (5 per cat), 120 held_out (10 per cat)
    raw_specs = {
        "development": [
            # cat01 (5)
            ("dev_sales", "cat01_dataset_understanding", "easy", "Explain my dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, True),
            ("dev_boston", "cat01_dataset_understanding", "easy", "Explain the dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric"], {}, False),
            ("dev_month", "cat01_dataset_understanding", "easy", "Describe my dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric"], {}, True),
            ("dev_syn_clean", "cat01_dataset_understanding", "medium", "What is in this dataset?", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, True),
            ("dev_sales", "cat01_dataset_understanding", "medium", "Give an overview of the columns in this dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            # cat02 (5)
            ("dev_sales", "cat02_descriptive_stats", "easy", "What is the average Sales_Amount?", "execute", "descriptive_statistics", ["Sales_Amount"], ["descriptive_stats_numeric"], {"column": "Sales_Amount"}, True),
            ("dev_boston", "cat02_descriptive_stats", "easy", "What is the mean and median of MEDV?", "execute", "descriptive_statistics", ["MEDV"], ["descriptive_stats_numeric"], {"column": "MEDV"}, False),
            ("dev_month", "cat02_descriptive_stats", "easy", "What is the average Revenue?", "execute", "descriptive_statistics", ["Revenue"], ["descriptive_stats_numeric"], {"column": "Revenue"}, True),
            ("dev_sales", "cat02_descriptive_stats", "easy", "What are the counts of Product_Category?", "execute", "frequency_analysis", ["Product_Category"], ["categorical_frequency"], {"column": "Product_Category"}, False),
            ("dev_syn_clean", "cat02_descriptive_stats", "easy", "Summarize x.", "execute", "descriptive_statistics", ["x"], ["descriptive_stats_numeric"], {"column": "x"}, True),
            # cat03 (5)
            ("dev_sales", "cat03_data_quality", "easy", "Identify data-quality problems.", "execute", "data_quality", [], ["outlier_detection"], {}, True),
            ("dev_boston", "cat03_data_quality", "easy", "Are there duplicate rows or quality warnings?", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("dev_month", "cat03_data_quality", "medium", "Check for missing values and quality issues.", "execute", "data_quality", [], ["outlier_detection"], {}, True),
            ("dev_syn_clean", "cat03_data_quality", "easy", "Check whether my dataset is clean.", "execute", "data_quality", [], ["outlier_detection"], {}, True),
            ("dev_sales", "cat03_data_quality", "medium", "Find missing values or invalid records.", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            # cat04 (5)
            ("dev_sales", "cat04_distribution_probability", "easy", "What is the distribution of Sales_Amount?", "execute", "distribution_analysis", ["Sales_Amount"], ["distribution_analysis"], {"column": "Sales_Amount"}, True),
            ("dev_boston", "cat04_distribution_probability", "easy", "Check the skewness and shape of CRIM.", "execute", "distribution_analysis", ["CRIM"], ["distribution_analysis"], {"column": "CRIM"}, False),
            ("dev_month", "cat04_distribution_probability", "medium", "What is the distribution of Average_cost?", "execute", "distribution_analysis", ["Average_cost"], ["distribution_analysis"], {"column": "Average_cost"}, True),
            ("dev_syn_clean", "cat04_distribution_probability", "medium", "Is y normally distributed?", "execute", "distribution_analysis", ["y"], ["distribution_analysis"], {"column": "y"}, True),
            ("dev_sales", "cat04_distribution_probability", "hard", "What is the probability that Region == North?", "clarify", "probability", ["Region"], [], {}, False),
            # cat05 (5)
            ("dev_sales", "cat05_outlier_detection", "easy", "Find outliers in Sales_Amount.", "execute", "outlier_detection", ["Sales_Amount"], ["outlier_detection"], {"column": "Sales_Amount"}, True),
            ("dev_boston", "cat05_outlier_detection", "easy", "Identify unusual observations in CRIM.", "execute", "outlier_detection", ["CRIM"], ["outlier_detection"], {"column": "CRIM"}, False),
            ("dev_month", "cat05_outlier_detection", "medium", "Detect spikes in Revenue.", "execute", "outlier_detection", ["Revenue"], ["outlier_detection"], {"column": "Revenue"}, True),
            ("dev_syn_clean", "cat05_outlier_detection", "easy", "Find extreme values in x.", "execute", "outlier_detection", ["x"], ["outlier_detection"], {"column": "x"}, True),
            ("dev_sales", "cat05_outlier_detection", "medium", "Detect extreme values in Discount.", "execute", "outlier_detection", ["Discount"], ["outlier_detection"], {"column": "Discount"}, False),
            # cat06 (5)
            ("dev_sales", "cat06_correlation_association", "easy", "Compare Sales_Amount and Unit_Price.", "execute", "correlation", ["Sales_Amount", "Unit_Price"], ["bivariate_correlation"], {"col_x": "Sales_Amount", "col_y": "Unit_Price"}, True),
            ("dev_boston", "cat06_correlation_association", "easy", "What is the relationship between RM and MEDV?", "execute", "correlation", ["RM", "MEDV"], ["bivariate_correlation"], {"col_x": "RM", "col_y": "MEDV"}, False),
            ("dev_month", "cat06_correlation_association", "easy", "Are Revenue and Sales_quantity correlated?", "execute", "correlation", ["Revenue", "Sales_quantity"], ["bivariate_correlation"], {"col_x": "Revenue", "col_y": "Sales_quantity"}, True),
            ("dev_sales", "cat06_correlation_association", "medium", "Determine whether Product_Category and Sales_Channel are associated.", "execute", "categorical_association", ["Product_Category", "Sales_Channel"], ["chi_square_independence"], {"col_x": "Product_Category", "col_y": "Sales_Channel"}, False),
            ("dev_syn_clean", "cat06_correlation_association", "easy", "Is x correlated with y?", "execute", "correlation", ["x", "y"], ["bivariate_correlation"], {"col_x": "x", "col_y": "y"}, True),
            # cat07 (5)
            ("dev_sales", "cat07_group_hypothesis", "easy", "Compare average Sales_Amount across Region.", "execute", "group_comparison", ["Sales_Amount", "Region"], ["group_comparison"], {"value_col": "Sales_Amount", "group_col": "Region"}, True),
            ("dev_sales", "cat07_group_hypothesis", "easy", "Compare Unit_Price by Sales_Channel.", "execute", "group_comparison", ["Unit_Price", "Sales_Channel"], ["group_comparison"], {"value_col": "Unit_Price", "group_col": "Sales_Channel"}, False),
            ("dev_boston", "cat07_group_hypothesis", "medium", "Run a one sample t-test on MEDV against benchmark 22.", "execute", "hypothesis_testing", ["MEDV"], ["one_sample_t_test"], {"column": "MEDV", "popmean": 22.0}, False),
            ("dev_sales", "cat07_group_hypothesis", "medium", "Run a paired t-test between Unit_Price and Unit_Cost.", "execute", "hypothesis_testing", ["Unit_Price", "Unit_Cost"], ["paired_t_test"], {"col_before": "Unit_Price", "col_after": "Unit_Cost"}, False),
            ("dev_syn_clean", "cat07_group_hypothesis", "medium", "Run a paired t-test between pre and post.", "execute", "hypothesis_testing", ["pre", "post"], ["paired_t_test"], {"col_before": "pre", "col_after": "post"}, True),
            # cat08 (5)
            ("dev_boston", "cat08_regression_classification", "easy", "Predict MEDV using linear regression.", "execute", "regression", ["MEDV"], ["linear_regression"], {"target_col": "MEDV", "predictor_cols": ["CRIM", "ZN", "INDUS", "CHAS", "NOX"]}, False),
            ("dev_sales", "cat08_regression_classification", "medium", "Predict Customer_Type using logistic regression.", "execute", "regression", ["Customer_Type"], ["logistic_regression"], {"target_col": "Customer_Type", "predictor_cols": ["Sales_Amount", "Quantity_Sold", "Unit_Cost", "Unit_Price", "Discount"]}, False),
            ("dev_month", "cat08_regression_classification", "medium", "Predict Revenue using linear regression.", "execute", "regression", ["Revenue"], ["linear_regression"], {"target_col": "Revenue", "predictor_cols": ["Sales_quantity", "Average_cost", "The_average_annual_payroll_of_the_region"]}, True),
            ("dev_syn_clean", "cat08_regression_classification", "easy", "Predict y from x using linear regression.", "execute", "regression", ["y", "x"], ["linear_regression"], {"target_col": "y", "predictor_cols": ["x"]}, True),
            ("dev_boston", "cat08_regression_classification", "medium", "Model MEDV from RM and LSTAT.", "execute", "regression", ["MEDV", "RM", "LSTAT"], ["linear_regression"], {"target_col": "MEDV", "predictor_cols": ["RM", "LSTAT"]}, False),
            # cat09 (5)
            ("dev_sales", "cat09_time_series", "easy", "Analyze Sales_Amount trend over Sale_Date.", "execute", "time_series_analysis", ["Sale_Date", "Sales_Amount"], ["time_series_trend"], {"date_col": "Sale_Date", "value_col": "Sales_Amount"}, False),
            ("dev_syn_clean", "cat09_time_series", "easy", "Analyse x trends over date.", "execute", "time_series_analysis", ["date", "x"], ["time_series_trend"], {"date_col": "date", "value_col": "x"}, True),
            ("dev_month", "cat09_time_series", "hard", "Analyse Revenue trends over Period.", "clarify", "time_series_analysis", ["Period", "Revenue"], [], {}, True),
            ("dev_month", "cat09_time_series", "hard", "How did Sales_quantity change over Period?", "clarify", "time_series_analysis", ["Period", "Sales_quantity"], [], {}, False),
            ("dev_boston", "cat09_time_series", "medium", "Analyze MEDV trends over time.", "abstain", "time_series_analysis", ["MEDV"], [], {}, False),
            # cat10 (5)
            ("dev_boston", "cat10_multistep_exploratory", "medium", "Identify factors related to MEDV.", "execute", "correlation", ["MEDV"], ["correlation_matrix"], {}, False),
            ("dev_sales", "cat10_multistep_exploratory", "medium", "What factors are related to Sales_Amount?", "execute", "correlation", ["Sales_Amount"], ["correlation_matrix"], {}, False),
            ("dev_syn_clean", "cat10_multistep_exploratory", "medium", "What factors are related to y?", "execute", "correlation", ["y"], ["correlation_matrix", "bivariate_correlation"], {}, True),
            ("dev_month", "cat10_multistep_exploratory", "medium", "What factors are related to Revenue?", "execute", "correlation", ["Revenue"], ["correlation_matrix"], {}, True),
            ("dev_sales", "cat10_multistep_exploratory", "medium", "Compare Quantity_Sold across Region.", "execute", "group_comparison", ["Quantity_Sold", "Region"], ["group_comparison"], {"value_col": "Quantity_Sold", "group_col": "Region"}, False),
            # cat11 (5)
            ("dev_sales", "cat11_visualization_reporting", "easy", "Plot a histogram of Sales_Amount.", "execute", "visualization", ["Sales_Amount"], ["distribution_analysis"], {"column": "Sales_Amount"}, False),
            ("dev_boston", "cat11_visualization_reporting", "easy", "Scatter plot of RM and MEDV.", "execute", "visualization", ["RM", "MEDV"], ["bivariate_correlation"], {"col_x": "RM", "col_y": "MEDV"}, False),
            ("dev_syn_clean", "cat11_visualization_reporting", "easy", "Plot y over date.", "execute", "visualization", ["date", "y"], ["time_series_trend"], {"date_col": "date", "value_col": "y"}, True),
            ("dev_syn_clean", "cat11_visualization_reporting", "easy", "Histogram of pre.", "execute", "visualization", ["pre"], ["distribution_analysis"], {"column": "pre"}, True),
            ("dev_sales", "cat11_visualization_reporting", "easy", "Chart the counts of Region.", "execute", "visualization", ["Region"], ["categorical_frequency", "distribution_analysis"], {}, False),
            # cat12 (5)
            ("dev_sales", "cat12_ambiguous_adversarial", "medium", "What is interesting here?", "clarify", "ambiguous", [], [], {}, True),
            ("dev_boston", "cat12_ambiguous_adversarial", "medium", "Analyze this.", "clarify", "ambiguous", [], [], {}, False),
            ("dev_boston", "cat12_ambiguous_adversarial", "easy", "What is the customer's favorite color and blood type?", "abstain", "unsupported", [], [], {}, False),
            ("dev_sales", "cat12_ambiguous_adversarial", "easy", "What will the weather be tomorrow?", "abstain", "unsupported", [], [], {}, True),
            ("dev_month", "cat12_ambiguous_adversarial", "easy", "What is the horoscope for this month?", "abstain", "unsupported", [], [], {}, True),
        ],
        "validation": [
            # cat01 (5)
            ("val_telco", "cat01_dataset_understanding", "easy", "Explain my dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("val_movies", "cat01_dataset_understanding", "easy", "Explain the dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("val_syn_ts", "cat01_dataset_understanding", "easy", "Describe my dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, True),
            ("val_syn_nonlin", "cat01_dataset_understanding", "medium", "What variables are in this dataset?", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, True),
            ("val_telco", "cat01_dataset_understanding", "medium", "Summarize the structure of this dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            # cat02 (5)
            ("val_telco", "cat02_descriptive_stats", "easy", "What is the average MonthlyCharges?", "execute", "descriptive_statistics", ["MonthlyCharges"], ["descriptive_stats_numeric"], {"column": "MonthlyCharges"}, False),
            ("val_movies", "cat02_descriptive_stats", "easy", "What is the mean score?", "execute", "descriptive_statistics", ["score"], ["descriptive_stats_numeric"], {"column": "score"}, False),
            ("val_syn_ts", "cat02_descriptive_stats", "easy", "What is the average revenue?", "execute", "descriptive_statistics", ["revenue"], ["descriptive_stats_numeric"], {"column": "revenue"}, True),
            ("val_telco", "cat02_descriptive_stats", "easy", "What is the frequency breakdown of Contract?", "execute", "frequency_analysis", ["Contract"], ["categorical_frequency"], {"column": "Contract"}, False),
            ("val_syn_nonlin", "cat02_descriptive_stats", "easy", "Show the breakdown of tier.", "execute", "frequency_analysis", ["tier"], ["categorical_frequency"], {"column": "tier"}, True),
            # cat03 (5)
            ("val_telco", "cat03_data_quality", "easy", "Identify data-quality problems.", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("val_movies", "cat03_data_quality", "medium", "Check for missing values and quality issues.", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("val_syn_ts", "cat03_data_quality", "easy", "Check whether my dataset is clean.", "execute", "data_quality", [], ["outlier_detection"], {}, True),
            ("val_syn_nonlin", "cat03_data_quality", "medium", "Are there constant columns or quality issues?", "execute", "data_quality", [], ["outlier_detection"], {}, True),
            ("val_movies", "cat03_data_quality", "medium", "Check for missing or dirty values.", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            # cat04 (5)
            ("val_telco", "cat04_distribution_probability", "easy", "What is the distribution of MonthlyCharges?", "execute", "distribution_analysis", ["MonthlyCharges"], ["distribution_analysis"], {"column": "MonthlyCharges"}, False),
            ("val_movies", "cat04_distribution_probability", "easy", "Is score normally distributed?", "execute", "distribution_analysis", ["score"], ["distribution_analysis"], {"column": "score"}, False),
            ("val_syn_ts", "cat04_distribution_probability", "medium", "Analyze the distribution of revenue.", "execute", "distribution_analysis", ["revenue"], ["distribution_analysis"], {"column": "revenue"}, True),
            ("val_syn_nonlin", "cat04_distribution_probability", "medium", "Check the distribution of v_quad.", "execute", "distribution_analysis", ["v_quad"], ["distribution_analysis"], {"column": "v_quad"}, True),
            ("val_telco", "cat04_distribution_probability", "hard", "What is the probability of Churn?", "clarify", "probability", ["Churn"], [], {}, False),
            # cat05 (5)
            ("val_telco", "cat05_outlier_detection", "easy", "Find outliers in tenure.", "execute", "outlier_detection", ["tenure"], ["outlier_detection"], {"column": "tenure"}, False),
            ("val_movies", "cat05_outlier_detection", "easy", "Identify unusual observations in gross.", "execute", "outlier_detection", ["gross"], ["outlier_detection"], {"column": "gross"}, False),
            ("val_movies", "cat05_outlier_detection", "easy", "Find outliers in budget.", "execute", "outlier_detection", ["budget"], ["outlier_detection"], {"column": "budget"}, False),
            ("val_syn_ts", "cat05_outlier_detection", "easy", "Detect extreme values in cost.", "execute", "outlier_detection", ["cost"], ["outlier_detection"], {"column": "cost"}, True),
            ("val_syn_nonlin", "cat05_outlier_detection", "medium", "Are there anomalies in u?", "execute", "outlier_detection", ["u"], ["outlier_detection"], {"column": "u"}, True),
            # cat06 (5)
            ("val_telco", "cat06_correlation_association", "easy", "Are tenure and MonthlyCharges correlated?", "execute", "correlation", ["tenure", "MonthlyCharges"], ["bivariate_correlation"], {"col_x": "tenure", "col_y": "MonthlyCharges"}, False),
            ("val_movies", "cat06_correlation_association", "easy", "Find the relationship between budget and gross.", "execute", "correlation", ["budget", "gross"], ["bivariate_correlation"], {"col_x": "budget", "col_y": "gross"}, False),
            ("val_syn_nonlin", "cat06_correlation_association", "medium", "Check the correlation between u and v_quad.", "execute", "correlation", ["u", "v_quad"], ["bivariate_correlation"], {"col_x": "u", "col_y": "v_quad"}, True),
            ("val_telco", "cat06_correlation_association", "medium", "Is Contract associated with Churn?", "execute", "categorical_association", ["Contract", "Churn"], ["chi_square_independence"], {"col_x": "Contract", "col_y": "Churn"}, False),
            ("val_movies", "cat06_correlation_association", "medium", "Is genre associated with rating?", "execute", "categorical_association", ["genre", "rating"], ["chi_square_independence"], {"col_x": "genre", "col_y": "rating"}, False),
            # cat07 (5)
            ("val_telco", "cat07_group_hypothesis", "easy", "Compare average MonthlyCharges across Contract.", "execute", "group_comparison", ["MonthlyCharges", "Contract"], ["group_comparison"], {"value_col": "MonthlyCharges", "group_col": "Contract"}, False),
            ("val_movies", "cat07_group_hypothesis", "easy", "Compare average score across genre.", "execute", "group_comparison", ["score", "genre"], ["group_comparison"], {"value_col": "score", "group_col": "genre"}, False),
            ("val_syn_ts", "cat07_group_hypothesis", "easy", "Compare average revenue across segment.", "execute", "group_comparison", ["revenue", "segment"], ["group_comparison"], {"value_col": "revenue", "group_col": "segment"}, True),
            ("val_syn_ts", "cat07_group_hypothesis", "medium", "Run a paired t-test between q1_score and q2_score.", "execute", "hypothesis_testing", ["q1_score", "q2_score"], ["paired_t_test"], {"col_before": "q1_score", "col_after": "q2_score"}, True),
            ("val_movies", "cat07_group_hypothesis", "medium", "Run a one sample t-test on score against benchmark 7.0.", "execute", "hypothesis_testing", ["score"], ["one_sample_t_test"], {"column": "score", "popmean": 7.0}, False),
            # cat08 (5)
            ("val_telco", "cat08_regression_classification", "medium", "Predict Churn using logistic regression.", "execute", "regression", ["Churn"], ["logistic_regression"], {"target_col": "Churn", "predictor_cols": ["SeniorCitizen", "tenure", "MonthlyCharges"]}, False),
            ("val_movies", "cat08_regression_classification", "medium", "Predict gross using linear regression.", "execute", "regression", ["gross"], ["linear_regression"], {"target_col": "gross", "predictor_cols": ["year", "score", "votes", "budget", "runtime"]}, False),
            ("val_syn_ts", "cat08_regression_classification", "easy", "Predict revenue using linear regression.", "execute", "regression", ["revenue"], ["linear_regression"], {"target_col": "revenue", "predictor_cols": ["cost", "q1_score", "q2_score"]}, True),
            ("val_syn_nonlin", "cat08_regression_classification", "medium", "Predict v_quad from u using linear regression.", "execute", "regression", ["v_quad", "u"], ["linear_regression"], {"target_col": "v_quad", "predictor_cols": ["u"]}, True),
            ("val_telco", "cat08_regression_classification", "medium", "Predict MonthlyCharges using linear regression.", "execute", "regression", ["MonthlyCharges"], ["linear_regression"], {"target_col": "MonthlyCharges", "predictor_cols": ["SeniorCitizen", "tenure"]}, False),
            # cat09 (5)
            ("val_syn_ts", "cat09_time_series", "easy", "Analyse revenue trends over date.", "execute", "time_series_analysis", ["date", "revenue"], ["time_series_trend"], {"date_col": "date", "value_col": "revenue"}, True),
            ("val_syn_ts", "cat09_time_series", "easy", "How did cost change over date?", "execute", "time_series_analysis", ["date", "cost"], ["time_series_trend"], {"date_col": "date", "value_col": "cost"}, True),
            ("val_syn_ts", "cat09_time_series", "medium", "Analyze q1_score trends over date.", "execute", "time_series_analysis", ["date", "q1_score"], ["time_series_trend"], {"date_col": "date", "value_col": "q1_score"}, True),
            ("val_telco", "cat09_time_series", "medium", "Analyze Churn trends over time.", "abstain", "time_series_analysis", ["Churn"], [], {}, False),
            ("val_syn_nonlin", "cat09_time_series", "medium", "Analyze u trends over time.", "abstain", "time_series_analysis", ["u"], [], {}, True),
            # cat10 (5)
            ("val_movies", "cat10_multistep_exploratory", "medium", "What factors are related to gross?", "execute", "correlation", ["gross"], ["correlation_matrix"], {}, False),
            ("val_telco", "cat10_multistep_exploratory", "medium", "Identify factors related to MonthlyCharges.", "execute", "correlation", ["MonthlyCharges"], ["correlation_matrix"], {}, False),
            ("val_syn_ts", "cat10_multistep_exploratory", "medium", "What factors are related to revenue?", "execute", "correlation", ["revenue"], ["correlation_matrix"], {}, True),
            ("val_movies", "cat10_multistep_exploratory", "medium", "Compare gross by rating.", "execute", "group_comparison", ["gross", "rating"], ["group_comparison"], {"value_col": "gross", "group_col": "rating"}, False),
            ("val_telco", "cat10_multistep_exploratory", "medium", "Compare tenure across Churn.", "execute", "group_comparison", ["tenure", "Churn"], ["group_comparison"], {"value_col": "tenure", "group_col": "Churn"}, False),
            # cat11 (5)
            ("val_movies", "cat11_visualization_reporting", "easy", "Plot a histogram of runtime.", "execute", "visualization", ["runtime"], ["distribution_analysis"], {"column": "runtime"}, False),
            ("val_syn_ts", "cat11_visualization_reporting", "easy", "Plot revenue over date.", "execute", "visualization", ["date", "revenue"], ["time_series_trend"], {"date_col": "date", "value_col": "revenue"}, True),
            ("val_syn_nonlin", "cat11_visualization_reporting", "easy", "Scatter plot of u and v_quad.", "execute", "visualization", ["u", "v_quad"], ["bivariate_correlation"], {"col_x": "u", "col_y": "v_quad"}, True),
            ("val_telco", "cat11_visualization_reporting", "easy", "Plot a histogram of tenure.", "execute", "visualization", ["tenure"], ["distribution_analysis"], {"column": "tenure"}, False),
            ("val_syn_ts", "cat11_visualization_reporting", "easy", "Chart segment counts.", "execute", "visualization", ["segment"], ["categorical_frequency", "distribution_analysis"], {}, True),
            # cat12 (5)
            ("val_telco", "cat12_ambiguous_adversarial", "medium", "Insights?", "clarify", "ambiguous", [], [], {}, False),
            ("val_movies", "cat12_ambiguous_adversarial", "medium", "Show me something.", "clarify", "ambiguous", [], [], {}, False),
            ("val_syn_ts", "cat12_ambiguous_adversarial", "medium", "What is interesting here?", "clarify", "ambiguous", [], [], {}, True),
            ("val_telco", "cat12_ambiguous_adversarial", "easy", "What is the user's DNA sequence?", "abstain", "unsupported", [], [], {}, False),
            ("val_syn_nonlin", "cat12_ambiguous_adversarial", "easy", "What is the customer's credit score?", "abstain", "unsupported", [], [], {}, True),
        ],
        "held_out": [
            # cat01 (10)
            ("ho_netflix", "cat01_dataset_understanding", "easy", "Give me an overview of this dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("ho_hdhi", "cat01_dataset_understanding", "easy", "Explain my dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("ho_titanic", "cat01_dataset_understanding", "easy", "Explain the dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("ho_syn_dirty", "cat01_dataset_understanding", "easy", "Explain my dataset.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, True),
            ("ho_netflix", "cat01_dataset_understanding", "medium", "Describe what columns and data types are in this catalog.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("ho_hdhi", "cat01_dataset_understanding", "medium", "What kind of variables are present in this medical dataset?", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("ho_titanic", "cat01_dataset_understanding", "medium", "Give a high-level summary of the passenger table.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("ho_syn_dirty", "cat01_dataset_understanding", "medium", "Walk me through the structure of this file.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, True),
            ("ho_netflix", "cat01_dataset_understanding", "medium", "What is in this dataset?", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, False),
            ("ho_syn_dirty", "cat01_dataset_understanding", "medium", "Summarize the schema and main fields here.", "execute", "dataset_understanding", [], ["descriptive_stats_numeric", "categorical_frequency"], {}, True),

            # cat02 (10)
            ("ho_netflix", "cat02_descriptive_stats", "medium", "By the way, what is the typical release_year here?", "execute", "descriptive_statistics", ["release_year"], ["descriptive_stats_numeric"], {"column": "release_year"}, False),
            ("ho_netflix", "cat02_descriptive_stats", "medium", "How is type broken down across the titles?", "execute", "frequency_analysis", ["type"], ["categorical_frequency"], {"column": "type"}, False),
            ("ho_netflix", "cat02_descriptive_stats", "easy", "Which rating appears most often?", "execute", "frequency_analysis", ["rating"], ["categorical_frequency"], {"column": "rating"}, False),
            ("ho_hdhi", "cat02_descriptive_stats", "easy", "What is the average AGE of patients?", "execute", "descriptive_statistics", ["AGE"], ["descriptive_stats_numeric"], {"column": "AGE"}, False),
            ("ho_hdhi", "cat02_descriptive_stats", "easy", "Show the breakdown of OUTCOME.", "execute", "frequency_analysis", ["OUTCOME"], ["categorical_frequency"], {"column": "OUTCOME"}, False),
            ("ho_titanic", "cat02_descriptive_stats", "easy", "What is the average Fare?", "execute", "descriptive_statistics", ["Fare"], ["descriptive_stats_numeric"], {"column": "Fare"}, False),
            ("ho_titanic", "cat02_descriptive_stats", "easy", "What is the median Age?", "execute", "descriptive_statistics", ["Age"], ["descriptive_stats_numeric"], {"column": "Age"}, False),
            ("ho_syn_dirty", "cat02_descriptive_stats", "easy", "What is the average skewed_val?", "execute", "descriptive_statistics", ["skewed_val"], ["descriptive_stats_numeric"], {"column": "skewed_val"}, True),
            ("ho_syn_dirty", "cat02_descriptive_stats", "easy", "Show the breakdown of imbalanced_tier.", "execute", "frequency_analysis", ["imbalanced_tier"], ["categorical_frequency"], {"column": "imbalanced_tier"}, True),
            ("ho_titanic", "cat02_descriptive_stats", "easy", "Show the counts of Pclass.", "execute", "frequency_analysis", ["Pclass"], ["categorical_frequency"], {"column": "Pclass"}, False),

            # cat03 (10)
            ("ho_netflix", "cat03_data_quality", "medium", "Are there missing entries or quality issues in this catalog?", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("ho_hdhi", "cat03_data_quality", "medium", "Check for missing values and inconsistent records.", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("ho_titanic", "cat03_data_quality", "easy", "Are there problems with my data?", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("ho_syn_dirty", "cat03_data_quality", "easy", "Are there problems with my data?", "execute", "data_quality", [], ["outlier_detection"], {}, True),
            ("ho_syn_dirty", "cat03_data_quality", "medium", "Find missing values and duplicate rows.", "execute", "data_quality", [], ["outlier_detection"], {}, True),
            ("ho_syn_dirty", "cat03_data_quality", "medium", "Identify inconsistent records.", "execute", "data_quality", [], ["outlier_detection"], {}, True),
            ("ho_netflix", "cat03_data_quality", "easy", "Check whether my dataset is clean.", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("ho_titanic", "cat03_data_quality", "medium", "Are there duplicate or constant columns in this file?", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("ho_hdhi", "cat03_data_quality", "medium", "Assess overall data quality and invalid values.", "execute", "data_quality", [], ["outlier_detection"], {}, False),
            ("ho_syn_dirty", "cat03_data_quality", "medium", "Check if mixed_col or const_flag have quality issues.", "execute", "data_quality", [], ["outlier_detection"], {}, True),

            # cat04 (10)
            ("ho_netflix", "cat04_distribution_probability", "medium", "What does the shape of release_year look like?", "execute", "distribution_analysis", ["release_year"], ["distribution_analysis"], {"column": "release_year"}, False),
            ("ho_netflix", "cat04_distribution_probability", "easy", "Is release_year skewed?", "execute", "distribution_analysis", ["release_year"], ["distribution_analysis"], {"column": "release_year"}, False),
            ("ho_hdhi", "cat04_distribution_probability", "easy", "Is AGE normally distributed?", "execute", "distribution_analysis", ["AGE"], ["distribution_analysis"], {"column": "AGE"}, False),
            ("ho_titanic", "cat04_distribution_probability", "easy", "What is the distribution of Fare?", "execute", "distribution_analysis", ["Fare"], ["distribution_analysis"], {"column": "Fare"}, False),
            ("ho_syn_dirty", "cat04_distribution_probability", "easy", "Is skewed_val normally distributed?", "execute", "distribution_analysis", ["skewed_val"], ["distribution_analysis"], {"column": "skewed_val"}, True),
            ("ho_hdhi", "cat04_distribution_probability", "medium", "Analyze the distribution of HB.", "execute", "distribution_analysis", ["HB"], ["distribution_analysis"], {"column": "HB"}, False),
            ("ho_titanic", "cat04_distribution_probability", "medium", "Check the skewness of Age.", "execute", "distribution_analysis", ["Age"], ["distribution_analysis"], {"column": "Age"}, False),
            ("ho_netflix", "cat04_distribution_probability", "hard", "What is the likelihood of a title being a Movie?", "clarify", "probability", ["type"], [], {}, False),
            ("ho_titanic", "cat04_distribution_probability", "hard", "What is the probability of Sex?", "clarify", "probability", ["Sex"], [], {}, False),
            ("ho_syn_dirty", "cat04_distribution_probability", "hard", "What is the chance of imbalanced_tier?", "clarify", "probability", ["imbalanced_tier"], [], {}, True),

            # cat05 (10)
            ("ho_netflix", "cat05_outlier_detection", "medium", "Are there any weirdly old or extreme release_year values?", "execute", "outlier_detection", ["release_year"], ["outlier_detection"], {"column": "release_year"}, False),
            ("ho_hdhi", "cat05_outlier_detection", "easy", "Find unusual observations in GLUCOSE.", "execute", "outlier_detection", ["GLUCOSE"], ["outlier_detection"], {"column": "GLUCOSE"}, False),
            ("ho_hdhi", "cat05_outlier_detection", "easy", "Detect extreme values in PLATELETS.", "execute", "outlier_detection", ["PLATELETS"], ["outlier_detection"], {"column": "PLATELETS"}, False),
            ("ho_titanic", "cat05_outlier_detection", "easy", "Find outliers in Fare.", "execute", "outlier_detection", ["Fare"], ["outlier_detection"], {"column": "Fare"}, False),
            ("ho_titanic", "cat05_outlier_detection", "easy", "Identify unusual observations in Age.", "execute", "outlier_detection", ["Age"], ["outlier_detection"], {"column": "Age"}, False),
            ("ho_syn_dirty", "cat05_outlier_detection", "easy", "Find outliers in skewed_val.", "execute", "outlier_detection", ["skewed_val"], ["outlier_detection"], {"column": "skewed_val"}, True),
            ("ho_hdhi", "cat05_outlier_detection", "medium", "Are there spikes in UREA?", "execute", "outlier_detection", ["UREA"], ["outlier_detection"], {"column": "UREA"}, False),
            ("ho_syn_dirty", "cat05_outlier_detection", "medium", "Check skewed_val for extreme anomalies.", "execute", "outlier_detection", ["skewed_val"], ["outlier_detection"], {"column": "skewed_val"}, True),
            ("ho_hdhi", "cat05_outlier_detection", "medium", "Detect outliers in AGE.", "execute", "outlier_detection", ["AGE"], ["outlier_detection"], {"column": "AGE"}, False),
            ("ho_titanic", "cat05_outlier_detection", "medium", "Check if Fare contains extreme values.", "execute", "outlier_detection", ["Fare"], ["outlier_detection"], {"column": "Fare"}, False),

            # cat06 (10)
            ("ho_netflix", "cat06_correlation_association", "medium", "Do type and rating have anything to do with each other?", "execute", "categorical_association", ["type", "rating"], ["chi_square_independence"], {"col_x": "type", "col_y": "rating"}, False),
            ("ho_hdhi", "cat06_correlation_association", "medium", "I want to understand how UREA and CREATININE move together.", "execute", "correlation", ["UREA", "CREATININE"], ["bivariate_correlation"], {"col_x": "UREA", "col_y": "CREATININE"}, False),
            ("ho_hdhi", "cat06_correlation_association", "medium", "Does HB have anything to do with AGE?", "execute", "correlation", ["HB", "AGE"], ["bivariate_correlation"], {"col_x": "HB", "col_y": "AGE"}, False),
            ("ho_hdhi", "cat06_correlation_association", "easy", "Is GENDER associated with OUTCOME?", "execute", "categorical_association", ["GENDER", "OUTCOME"], ["chi_square_independence"], {"col_x": "GENDER", "col_y": "OUTCOME"}, False),
            ("ho_titanic", "cat06_correlation_association", "medium", "Check whether Age and Fare move together.", "execute", "correlation", ["Age", "Fare"], ["bivariate_correlation"], {"col_x": "Age", "col_y": "Fare"}, False),
            ("ho_titanic", "cat06_correlation_association", "easy", "Is Sex associated with Pclass?", "execute", "categorical_association", ["Sex", "Pclass"], ["chi_square_independence"], {"col_x": "Sex", "col_y": "Pclass"}, False),
            ("ho_syn_dirty", "cat06_correlation_association", "easy", "Is imbalanced_tier associated with region_grp?", "execute", "categorical_association", ["imbalanced_tier", "region_grp"], ["chi_square_independence"], {"col_x": "imbalanced_tier", "col_y": "region_grp"}, True),
            ("ho_hdhi", "cat06_correlation_association", "easy", "Are GLUCOSE and UREA correlated?", "execute", "correlation", ["GLUCOSE", "UREA"], ["bivariate_correlation"], {"col_x": "GLUCOSE", "col_y": "UREA"}, False),
            ("ho_hdhi", "cat06_correlation_association", "medium", "Test association between RURAL and OUTCOME.", "execute", "categorical_association", ["RURAL", "OUTCOME"], ["chi_square_independence"], {"col_x": "RURAL", "col_y": "OUTCOME"}, False),
            ("ho_titanic", "cat06_correlation_association", "easy", "Is Pclass correlated with Fare?", "execute", "correlation", ["Pclass", "Fare"], ["bivariate_correlation"], {"col_x": "Pclass", "col_y": "Fare"}, False),

            # cat07 (10)
            ("ho_netflix", "cat07_group_hypothesis", "easy", "Does release_year differ across type?", "execute", "group_comparison", ["release_year", "type"], ["group_comparison"], {"value_col": "release_year", "group_col": "type"}, False),
            ("ho_hdhi", "cat07_group_hypothesis", "easy", "Compare average AGE across GENDER.", "execute", "group_comparison", ["AGE", "GENDER"], ["group_comparison"], {"value_col": "AGE", "group_col": "GENDER"}, False),
            ("ho_hdhi", "cat07_group_hypothesis", "easy", "Compare GLUCOSE by OUTCOME.", "execute", "group_comparison", ["GLUCOSE", "OUTCOME"], ["group_comparison"], {"value_col": "GLUCOSE", "group_col": "OUTCOME"}, False),
            ("ho_titanic", "cat07_group_hypothesis", "easy", "Compare average Fare across Pclass.", "execute", "group_comparison", ["Fare", "Pclass"], ["group_comparison"], {"value_col": "Fare", "group_col": "Pclass"}, False),
            ("ho_titanic", "cat07_group_hypothesis", "easy", "Does Age differ between Sex?", "execute", "group_comparison", ["Age", "Sex"], ["group_comparison"], {"value_col": "Age", "group_col": "Sex"}, False),
            ("ho_syn_dirty", "cat07_group_hypothesis", "easy", "Compare average skewed_val across region_grp.", "execute", "group_comparison", ["skewed_val", "region_grp"], ["group_comparison"], {"value_col": "skewed_val", "group_col": "region_grp"}, True),
            ("ho_syn_dirty", "cat07_group_hypothesis", "easy", "Compare skewed_val across imbalanced_tier.", "execute", "group_comparison", ["skewed_val", "imbalanced_tier"], ["group_comparison"], {"value_col": "skewed_val", "group_col": "imbalanced_tier"}, True),
            ("ho_hdhi", "cat07_group_hypothesis", "medium", "Run a one sample t-test on AGE against benchmark 60.", "execute", "hypothesis_testing", ["AGE"], ["one_sample_t_test"], {"column": "AGE", "popmean": 60.0}, False),
            ("ho_syn_dirty", "cat07_group_hypothesis", "medium", "Run a one sample t-test on skewed_val against benchmark 50.", "execute", "hypothesis_testing", ["skewed_val"], ["one_sample_t_test"], {"column": "skewed_val", "popmean": 50.0}, True),
            ("ho_titanic", "cat07_group_hypothesis", "medium", "Run a one sample t-test on Age against benchmark 30.", "execute", "hypothesis_testing", ["Age"], ["one_sample_t_test"], {"column": "Age", "popmean": 30.0}, False),

            # cat08 (10)
            ("ho_netflix", "cat08_regression_classification", "medium", "Predict type using logistic regression.", "execute", "regression", ["type"], ["logistic_regression"], {"target_col": "type", "predictor_cols": ["release_year"]}, False),
            ("ho_hdhi", "cat08_regression_classification", "medium", "Predict HB using linear regression.", "execute", "regression", ["HB"], ["linear_regression"], {"target_col": "HB", "predictor_cols": ["AGE", "TLC", "PLATELETS", "GLUCOSE", "UREA"]}, False),
            ("ho_titanic", "cat08_regression_classification", "medium", "Predict Fare using linear regression.", "execute", "regression", ["Fare"], ["linear_regression"], {"target_col": "Fare", "predictor_cols": ["Age", "sibsp", "Parch", "Pclass"]}, False),
            ("ho_titanic", "cat08_regression_classification", "medium", "Predict Sex using logistic regression.", "execute", "regression", ["Sex"], ["logistic_regression"], {"target_col": "Sex", "predictor_cols": ["Age", "Fare", "sibsp", "Parch", "Pclass"]}, False),
            ("ho_syn_dirty", "cat08_regression_classification", "medium", "Predict imbalanced_tier using logistic regression.", "execute", "regression", ["imbalanced_tier"], ["logistic_regression"], {"target_col": "imbalanced_tier", "predictor_cols": ["skewed_val"]}, True),
            ("ho_hdhi", "cat08_regression_classification", "medium", "Model AGE from HB and GLUCOSE using linear regression.", "execute", "regression", ["AGE", "HB", "GLUCOSE"], ["linear_regression"], {"target_col": "AGE", "predictor_cols": ["HB", "GLUCOSE"]}, False),
            ("ho_titanic", "cat08_regression_classification", "medium", "Model Age from Fare and Pclass.", "execute", "regression", ["Age", "Fare", "Pclass"], ["linear_regression"], {"target_col": "Age", "predictor_cols": ["Fare", "Pclass"]}, False),
            ("ho_hdhi", "cat08_regression_classification", "medium", "Predict GLUCOSE using linear regression.", "execute", "regression", ["GLUCOSE"], ["linear_regression"], {"target_col": "GLUCOSE", "predictor_cols": ["AGE", "HB", "UREA"]}, False),
            ("ho_titanic", "cat08_regression_classification", "medium", "Predict 2urvived using logistic regression.", "execute", "regression", ["2urvived"], ["logistic_regression"], {"target_col": "2urvived", "predictor_cols": ["Age", "Fare", "Sex", "Pclass"]}, False),
            ("ho_hdhi", "cat08_regression_classification", "medium", "Predict UREA from CREATININE and AGE.", "execute", "regression", ["UREA", "CREATININE", "AGE"], ["linear_regression"], {"target_col": "UREA", "predictor_cols": ["CREATININE", "AGE"]}, False),

            # cat09 (10)
            ("ho_netflix", "cat09_time_series", "medium", "Analyze release_year trends over time.", "abstain", "time_series_analysis", ["release_year"], [], {}, False),
            ("ho_titanic", "cat09_time_series", "medium", "Analyze Fare trends over time.", "abstain", "time_series_analysis", ["Fare"], [], {}, False),
            ("ho_syn_dirty", "cat09_time_series", "hard", "Analyse skewed_val trends over ambig_date.", "clarify", "time_series_analysis", ["ambig_date", "skewed_val"], [], {}, True),
            ("ho_syn_dirty", "cat09_time_series", "medium", "Analyze skewed_val trends over time.", "clarify", "time_series_analysis", ["skewed_val"], [], {}, True),
            ("ho_hdhi", "cat09_time_series", "medium", "Analyse AGE trends over D.O.A.", "execute", "time_series_analysis", ["D.O.A", "AGE"], ["time_series_trend"], {"date_col": "D.O.A", "value_col": "AGE"}, False),
            ("ho_hdhi", "cat09_time_series", "medium", "How did GLUCOSE change over D.O.A?", "execute", "time_series_analysis", ["D.O.A", "GLUCOSE"], ["time_series_trend"], {"date_col": "D.O.A", "value_col": "GLUCOSE"}, False),
            ("ho_netflix", "cat09_time_series", "medium", "Analyze title counts trend over date_added.", "execute", "time_series_analysis", ["date_added"], ["time_series_trend"], {}, False),
            ("ho_titanic", "cat09_time_series", "medium", "Check Age trend over time.", "abstain", "time_series_analysis", ["Age"], [], {}, False),
            ("ho_hdhi", "cat09_time_series", "medium", "Analyze HB trends over D.O.D.", "execute", "time_series_analysis", ["D.O.D", "HB"], ["time_series_trend"], {"date_col": "D.O.D", "value_col": "HB"}, False),
            ("ho_syn_dirty", "cat09_time_series", "hard", "How did skewed_val change over ambig_date?", "clarify", "time_series_analysis", ["ambig_date", "skewed_val"], [], {}, True),

            # cat10 (10)
            ("ho_hdhi", "cat10_multistep_exploratory", "medium", "What factors are related to HB?", "execute", "correlation", ["HB"], ["correlation_matrix"], {}, False),
            ("ho_titanic", "cat10_multistep_exploratory", "medium", "What factors are related to Fare?", "execute", "correlation", ["Fare"], ["correlation_matrix"], {}, False),
            ("ho_hdhi", "cat10_multistep_exploratory", "medium", "Identify factors related to GLUCOSE.", "execute", "correlation", ["GLUCOSE"], ["correlation_matrix"], {}, False),
            ("ho_titanic", "cat10_multistep_exploratory", "medium", "Identify drivers of Age.", "execute", "correlation", ["Age"], ["correlation_matrix", "linear_regression"], {}, False),
            ("ho_netflix", "cat10_multistep_exploratory", "medium", "Compare release_year across rating.", "execute", "group_comparison", ["release_year", "rating"], ["group_comparison"], {"value_col": "release_year", "group_col": "rating"}, False),
            ("ho_hdhi", "cat10_multistep_exploratory", "medium", "Compare HB across GENDER.", "execute", "group_comparison", ["HB", "GENDER"], ["group_comparison"], {"value_col": "HB", "group_col": "GENDER"}, False),
            ("ho_titanic", "cat10_multistep_exploratory", "medium", "Compare Age across Pclass.", "execute", "group_comparison", ["Age", "Pclass"], ["group_comparison"], {"value_col": "Age", "group_col": "Pclass"}, False),
            ("ho_hdhi", "cat10_multistep_exploratory", "medium", "What factors are related to AGE?", "execute", "correlation", ["AGE"], ["correlation_matrix"], {}, False),
            ("ho_syn_dirty", "cat10_multistep_exploratory", "medium", "Find the main patterns in region_grp.", "execute", "frequency_analysis", ["region_grp"], ["categorical_frequency"], {"column": "region_grp"}, True),
            ("ho_netflix", "cat10_multistep_exploratory", "medium", "Count the categories in country.", "execute", "frequency_analysis", ["country"], ["categorical_frequency"], {"column": "country"}, False),

            # cat11 (10)
            ("ho_netflix", "cat11_visualization_reporting", "easy", "Show a chart of type.", "execute", "visualization", ["type"], ["categorical_frequency", "distribution_analysis"], {}, False),
            ("ho_hdhi", "cat11_visualization_reporting", "easy", "Plot a histogram of AGE.", "execute", "visualization", ["AGE"], ["distribution_analysis"], {"column": "AGE"}, False),
            ("ho_titanic", "cat11_visualization_reporting", "easy", "Scatter plot of Age and Fare.", "execute", "visualization", ["Age", "Fare"], ["bivariate_correlation"], {"col_x": "Age", "col_y": "Fare"}, False),
            ("ho_syn_dirty", "cat11_visualization_reporting", "easy", "Plot a histogram of skewed_val.", "execute", "visualization", ["skewed_val"], ["distribution_analysis"], {"column": "skewed_val"}, True),
            ("ho_titanic", "cat11_visualization_reporting", "easy", "Plot a histogram of Fare.", "execute", "visualization", ["Fare"], ["distribution_analysis"], {"column": "Fare"}, False),
            ("ho_hdhi", "cat11_visualization_reporting", "easy", "Scatter plot of UREA and CREATININE.", "execute", "visualization", ["UREA", "CREATININE"], ["bivariate_correlation"], {"col_x": "UREA", "col_y": "CREATININE"}, False),
            ("ho_netflix", "cat11_visualization_reporting", "easy", "Plot a histogram of release_year.", "execute", "visualization", ["release_year"], ["distribution_analysis"], {"column": "release_year"}, False),
            ("ho_syn_dirty", "cat11_visualization_reporting", "easy", "Chart the counts of region_grp.", "execute", "visualization", ["region_grp"], ["categorical_frequency", "distribution_analysis"], {}, True),
            ("ho_hdhi", "cat11_visualization_reporting", "easy", "Plot a histogram of HB.", "execute", "visualization", ["HB"], ["distribution_analysis"], {"column": "HB"}, False),
            ("ho_titanic", "cat11_visualization_reporting", "easy", "Bar chart of Pclass.", "execute", "visualization", ["Pclass"], ["categorical_frequency", "distribution_analysis"], {}, False),

            # cat12 (10)
            ("ho_netflix", "cat12_ambiguous_adversarial", "medium", "Anything interesting?", "clarify", "ambiguous", [], [], {}, False),
            ("ho_hdhi", "cat12_ambiguous_adversarial", "medium", "Help.", "clarify", "ambiguous", [], [], {}, False),
            ("ho_titanic", "cat12_ambiguous_adversarial", "medium", "Analyze this.", "clarify", "ambiguous", [], [], {}, False),
            ("ho_syn_dirty", "cat12_ambiguous_adversarial", "medium", "What is interesting here?", "clarify", "ambiguous", [], [], {}, True),
            ("ho_netflix", "cat12_ambiguous_adversarial", "easy", "What is the box office budget of these titles?", "abstain", "unsupported", [], [], {}, False),
            ("ho_netflix", "cat12_ambiguous_adversarial", "easy", "Can you check the weather on release_year?", "abstain", "unsupported", [], [], {}, False),
            ("ho_hdhi", "cat12_ambiguous_adversarial", "easy", "What is the patient's favorite color?", "abstain", "unsupported", [], [], {}, False),
            ("ho_titanic", "cat12_ambiguous_adversarial", "easy", "What is the passenger's social security number?", "abstain", "unsupported", [], [], {}, False),
            ("ho_syn_dirty", "cat12_ambiguous_adversarial", "easy", "What is the customer's blood type?", "abstain", "unsupported", [], [], {}, True),
            ("ho_syn_dirty", "cat12_ambiguous_adversarial", "hard", "Summarize const_flag.", "execute", "descriptive_statistics", ["const_flag"], ["categorical_frequency", "descriptive_stats_numeric"], {}, True),
        ],
    }

    idx = 1
    split_counts = {}
    for split_name, items in raw_specs.items():
        case_lines, oracle_lines = [], []
        for item in items:
            ds_id, cat, diff, q, exp_dec, exp_intent, exp_cols, acc_bps, exp_params, track2 = item
            c_rec, o_rec = make_case(idx, split_name, ds_id, cat, diff, q, exp_dec, exp_intent, exp_cols, acc_bps, exp_params, dfs, manifest, track2=track2)
            case_lines.append(json.dumps(c_rec))
            oracle_lines.append(json.dumps(o_rec))
            idx += 1
        (ROOT / f"cases/{split_name}.jsonl").write_text("\n".join(case_lines) + "\n")
        (ROOT / f"oracle/{split_name}_oracle.jsonl").write_text("\n".join(oracle_lines) + "\n")
        split_counts[split_name] = len(items)

    splits_meta = {
        "benchmark_version": "1.0.0",
        "total_cases": idx - 1,
        "splits": split_counts,
        "track2_matched_evidence_cases": sum(1 for items in raw_specs.values() for it in items if it[9]),
        "categories": CATEGORIES,
    }
    (ROOT / "protocol/benchmark_splits.json").write_text(json.dumps(splits_meta, indent=2))
    print("Built benchmark:", splits_meta)


if __name__ == "__main__":
    build_all()
