"""Linear and Logistic Regression with Leakage, Type Safety & Multicollinearity Diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, train_test_split

from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.schemas import AnalysisResult, ExecutionStatus
from ai_csv_data_analyst.parser import parse_numeric_auditable
from ai_csv_data_analyst.statistics.statistical_validation import make_result


def _check_leakage_risk(target: str, predictors: list[str]) -> list[str]:
    warnings: list[str] = []
    t_low = target.lower()
    if "total" in t_low or "sum" in t_low or "net" in t_low:
        for p in predictors:
            p_low = p.lower()
            if any(k in p_low for k in ("subtotal", "tax", "discount", "price", "qty", "quantity", "amount")):
                warnings.append(
                    f"Potential target leakage: predictor '{p}' may mathematically contribute to '{target}'."
                )
    return warnings


def _parse_numeric_column_aligned(
    df: pd.DataFrame,
    column: str,
    cfg: ProfilingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse a DataFrame column in a single pass, returning (values, valid_mask)."""
    raw_list = df[column].tolist()
    n = len(raw_list)
    vals = np.empty(n, dtype=float)
    mask = np.zeros(n, dtype=bool)
    for i, val in enumerate(raw_list):
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        s = str(val)
        if cfg.is_missing_token(s, column):
            continue
        res = parse_numeric_auditable(s, config=cfg)
        if res.is_valid and isinstance(res.parsed_value, (int, float)) and math.isfinite(float(res.parsed_value)):
            vals[i] = float(res.parsed_value)
            mask[i] = True
    return vals, mask


def run_linear_regression(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: list[str],
    config: ProfilingConfig | None = None,
    random_state: int = 42,
) -> AnalysisResult:
    """Simple or Multiple OLS Linear Regression with residual, leakage & VIF diagnostics."""
    if not isinstance(predictor_cols, list) or not predictor_cols:
        return make_result(
            "linear_regression",
            {"target": target_col, "predictors": predictor_cols},
            {},
            0,
            {},
            errors=["predictor_cols must be a non-empty list of column names."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )
    if target_col not in df.columns:
        return make_result(
            "linear_regression",
            {"target": target_col, "predictors": predictor_cols},
            {},
            0,
            {},
            errors=[f"Target column '{target_col}' not found."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )
    missing_preds = [p for p in predictor_cols if p not in df.columns]
    if missing_preds:
        return make_result(
            "linear_regression",
            {"target": target_col, "predictors": predictor_cols},
            {},
            0,
            {},
            errors=[f"Predictor column(s) not found: {missing_preds}."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )
    if target_col in predictor_cols:
        return make_result(
            "linear_regression",
            {"target": target_col, "predictors": predictor_cols},
            {},
            0,
            {},
            errors=[f"Target leakage rejected: '{target_col}' cannot be in predictor_cols."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    # Deduplicate predictors while preserving order
    unique_preds = list(dict.fromkeys(predictor_cols))
    cfg = config or ProfilingConfig()
    cols = [target_col] + unique_preds

    parsed_vals: dict[str, np.ndarray] = {}
    combined_mask = np.ones(len(df), dtype=bool)
    for c in cols:
        v, m = _parse_numeric_column_aligned(df, c, cfg)
        parsed_vals[c] = v
        combined_mask &= m

    n = int(np.sum(combined_mask))
    k = len(unique_preds)
    if n <= k + 2:
        return make_result(
            "linear_regression",
            {"target": target_col, "predictors": unique_preds},
            {},
            n,
            {},
            errors=[f"Insufficient complete observations ({n}) for {k} predictor(s)."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    y = parsed_vals[target_col][combined_mask]
    if np.all(y == y[0]):
        return make_result(
            "linear_regression",
            {"target": target_col, "predictors": unique_preds},
            {},
            n,
            {},
            errors=[f"Target column '{target_col}' is constant; regression is undefined."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    X_df = pd.DataFrame({c: parsed_vals[c][combined_mask] for c in unique_preds})
    X = sm.add_constant(X_df, has_constant="add")
    model = sm.OLS(y, X).fit()

    residuals = model.resid
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    # VIF for multiple regression
    vifs: dict[str, float] = {}
    if k >= 2:
        X_mat = X_df.values
        for j, col_name in enumerate(unique_preds):
            y_j = X_mat[:, j]
            X_other = np.delete(X_mat, j, axis=1)
            X_other_c = np.column_stack([np.ones(len(y_j)), X_other])
            r2_j = sm.OLS(y_j, X_other_c).fit().rsquared
            vifs[col_name] = round(float(1.0 / (1.0 - r2_j)) if r2_j < 0.9999 else 9999.0, 3)

    warnings = _check_leakage_risk(target_col, unique_preds)
    high_vif = [c for c, v in vifs.items() if v > 10.0]
    if high_vif:
        warnings.append(f"High multicollinearity detected (VIF > 10) for: {high_vif}.")

    coeffs = {
        str(name): {
            "coefficient": round(float(model.params[name]), 6),
            "std_err": round(float(model.bse[name]), 6),
            "p_value": round(float(model.pvalues[name]), 6) if math.isfinite(float(model.pvalues[name])) else None,
        }
        for name in model.params.index
    }

    # Predictive out-of-sample evaluation (separate from explanatory OLS fit)
    predictive_eval: dict[str, Any]
    if n >= 20:
        X_train, X_test, y_train, y_test = train_test_split(
            X_df.values, y, test_size=0.2, random_state=random_state
        )
        X_tr_c = np.column_stack([np.ones(len(X_train)), X_train])
        X_te_c = np.column_stack([np.ones(len(X_test)), X_test])
        tr_model = sm.OLS(y_train, X_tr_c).fit()
        y_pred = tr_model.predict(X_te_c)
        test_mae = float(mean_absolute_error(y_test, y_pred))
        test_mse = float(mean_squared_error(y_test, y_pred))
        test_rmse = float(math.sqrt(test_mse))
        test_r2 = float(r2_score(y_test, y_pred)) if len(y_test) >= 2 and not np.all(y_test == y_test[0]) else None
        predictive_eval = {
            "status": "evaluated",
            "random_state": random_state,
            "train_size": int(len(y_train)),
            "test_size": int(len(y_test)),
            "test_mae": round(test_mae, 6),
            "test_mse": round(test_mse, 6),
            "test_rmse": round(test_rmse, 6),
            "test_r_squared": round(test_r2, 6) if test_r2 is not None and math.isfinite(test_r2) else None,
        }
        if n >= 25:
            kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
            cv_rmses: list[float] = []
            cv_r2s: list[float] = []
            for tr_idx, te_idx in kf.split(X_df.values):
                m_cv = sm.OLS(y[tr_idx], np.column_stack([np.ones(len(tr_idx)), X_df.values[tr_idx]])).fit()
                p_cv = m_cv.predict(np.column_stack([np.ones(len(te_idx)), X_df.values[te_idx]]))
                cv_rmses.append(float(math.sqrt(mean_squared_error(y[te_idx], p_cv))))
                if not np.all(y[te_idx] == y[te_idx][0]):
                    cv_r2s.append(float(r2_score(y[te_idx], p_cv)))
            predictive_eval["cv_folds"] = 5
            predictive_eval["cv_rmse_mean"] = round(float(np.mean(cv_rmses)), 6)
            if cv_r2s:
                predictive_eval["cv_r_squared_mean"] = round(float(np.mean(cv_r2s)), 6)
    else:
        predictive_eval = {
            "status": "skipped_small_sample",
            "reason": f"Sample size n={n} < 20; held-out predictive evaluation skipped.",
        }
        warnings.append("Sample size n < 20: explanatory OLS fit reported without held-out predictive evaluation.")

    return make_result(
        procedure_name="linear_regression",
        input_references={"target": target_col, "predictors": unique_preds},
        parameters={"model_type": "OLS", "random_state": random_state},
        sample_size=n,
        outputs={
            "target": target_col,
            "predictors": unique_preds,
            "r_squared": round(float(model.rsquared), 6),
            "adjusted_r_squared": round(float(model.rsquared_adj), 6),
            "rmse": round(rmse, 6),
            "f_statistic": round(float(model.fvalue), 6) if model.fvalue is not None and math.isfinite(float(model.fvalue)) else None,
            "f_p_value": round(float(model.f_pvalue), 6) if model.f_pvalue is not None and math.isfinite(float(model.f_pvalue)) else None,
            "coefficients": coeffs,
            "vif": vifs,
            "residual_summary": {
                "mean": round(float(np.mean(residuals)), 6),
                "std_dev": round(float(np.std(residuals, ddof=1)), 6),
            },
            "predictive_evaluation": predictive_eval,
            "evaluation_note": "Distinguishes in-sample explanatory OLS fit from out-of-sample predictive evaluation.",
        },
        warnings=warnings,
    )


def run_logistic_regression(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: list[str],
    config: ProfilingConfig | None = None,
    random_state: int = 42,
) -> AnalysisResult:
    """Binary Logistic Regression with accuracy, ROC-AUC, and odds ratios."""
    if not isinstance(predictor_cols, list) or not predictor_cols:
        return make_result(
            "logistic_regression",
            {"target": target_col, "predictors": predictor_cols},
            {},
            0,
            {},
            errors=["predictor_cols must be a non-empty list of column names."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )
    if target_col not in df.columns:
        return make_result(
            "logistic_regression",
            {"target": target_col, "predictors": predictor_cols},
            {},
            0,
            {},
            errors=[f"Target column '{target_col}' not found."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )
    missing_preds = [p for p in predictor_cols if p not in df.columns]
    if missing_preds:
        return make_result(
            "logistic_regression",
            {"target": target_col, "predictors": predictor_cols},
            {},
            0,
            {},
            errors=[f"Predictor column(s) not found: {missing_preds}."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )
    if target_col in predictor_cols:
        return make_result(
            "logistic_regression",
            {"target": target_col, "predictors": predictor_cols},
            {},
            0,
            {},
            errors=[f"Target leakage rejected: '{target_col}' cannot be in predictor_cols."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    unique_preds = list(dict.fromkeys(predictor_cols))
    cfg = config or ProfilingConfig()

    # Parse target respecting ProfilingConfig missing tokens
    raw_targets = df[target_col].tolist()
    target_strs: list[str | None] = []
    target_mask = np.zeros(len(df), dtype=bool)
    for i, val in enumerate(raw_targets):
        if val is None or (isinstance(val, float) and math.isnan(val)):
            target_strs.append(None)
            continue
        s = str(val).strip()
        if not s or cfg.is_missing_token(s, target_col):
            target_strs.append(None)
            continue
        target_strs.append(s)
        target_mask[i] = True

    combined_mask = target_mask.copy()
    parsed_preds: dict[str, np.ndarray] = {}
    for p in unique_preds:
        v, m = _parse_numeric_column_aligned(df, p, cfg)
        parsed_preds[p] = v
        combined_mask &= m

    valid_targets = [target_strs[i] for i in range(len(df)) if combined_mask[i] and target_strs[i] is not None]
    unique_classes = sorted(set(valid_targets))
    n = len(valid_targets)
    if len(unique_classes) != 2 or n < 10:
        return make_result(
            "logistic_regression",
            {"target": target_col, "predictors": unique_preds},
            {},
            n,
            {},
            errors=[f"Logistic regression requires a binary target with >=10 complete rows (found {len(unique_classes)} classes, n={n})."],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    pos_label = unique_classes[1]
    y = np.asarray([1 if t == pos_label else 0 for t in valid_targets], dtype=int)
    X = np.column_stack([parsed_preds[p][combined_mask] for p in unique_preds])

    try:
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X, y)
        probs = clf.predict_proba(X)[:, 1]
        preds = clf.predict(X)
        acc = float(accuracy_score(y, preds))
        auc = float(roc_auc_score(y, probs))
        ll = float(log_loss(y, probs))

        # Held-out classification evaluation
        min_class_count = int(min(np.sum(y == 0), np.sum(y == 1)))
        predictive_eval: dict[str, Any]
        if n >= 20 and min_class_count >= 5:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=random_state, stratify=y
            )
            clf_eval = LogisticRegression(max_iter=1000)
            clf_eval.fit(X_tr, y_tr)
            te_preds = clf_eval.predict(X_te)
            te_probs = clf_eval.predict_proba(X_te)[:, 1]
            cm = confusion_matrix(y_te, te_preds, labels=[0, 1]).tolist()
            te_auc = float(roc_auc_score(y_te, te_probs)) if len(set(y_te)) == 2 else None
            predictive_eval = {
                "status": "evaluated",
                "random_state": random_state,
                "train_size": int(len(y_tr)),
                "test_size": int(len(y_te)),
                "test_accuracy": round(float(accuracy_score(y_te, te_preds)), 6),
                "test_precision": round(float(precision_score(y_te, te_preds, zero_division=0)), 6),
                "test_recall": round(float(recall_score(y_te, te_preds, zero_division=0)), 6),
                "test_f1": round(float(f1_score(y_te, te_preds, zero_division=0)), 6),
                "confusion_matrix": cm,
                "test_roc_auc": round(te_auc, 6) if te_auc is not None else None,
            }
        else:
            predictive_eval = {
                "status": "skipped_small_sample",
                "reason": f"Requires n >= 20 and >= 5 samples per class for stratified split (n={n}, min_class={min_class_count}).",
            }
    except Exception as e:
        return make_result(
            "logistic_regression",
            {"target": target_col, "predictors": unique_preds},
            {},
            n,
            {},
            errors=[f"Logistic regression failed to converge or compute metrics: {e}"],
            status=ExecutionStatus.FAILED,
            evidence_strength="none",
        )

    return make_result(
        procedure_name="logistic_regression",
        input_references={"target": target_col, "predictors": unique_preds, "positive_class": pos_label},
        parameters={"model_type": "LogisticRegression", "random_state": random_state},
        sample_size=n,
        outputs={
            "positive_class": pos_label,
            "accuracy": round(acc, 6),
            "roc_auc": round(auc, 6),
            "log_loss": round(ll, 6),
            "intercept": round(float(clf.intercept_[0]), 6),
            "coefficients": {
                p: {
                    "coef": round(float(c), 6),
                    "odds_ratio": round(float(math.exp(min(20.0, max(-20.0, c)))), 6),
                }
                for p, c in zip(unique_preds, clf.coef_[0])
            },
            "predictive_evaluation": predictive_eval,
            "evaluation_note": "Distinguishes in-sample fit from stratified held-out test metrics.",
        },
        warnings=_check_leakage_risk(target_col, unique_preds),
    )
