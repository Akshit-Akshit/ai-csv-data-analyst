"""Paired Statistical Comparison: Cluster Bootstrap CIs, McNemar's Test, Paired t-test, Holm-Bonferroni."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


def cluster_bootstrap_diff_ci(
    values_b: list[float],
    values_a: list[float],
    cluster_ids: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """95% bootstrap CI for mean(B - A) clustered by dataset_id."""
    diffs = np.asarray(values_b, dtype=float) - np.asarray(values_a, dtype=float)
    clusters: dict[str, list[float]] = {}
    for d, cid in zip(diffs, cluster_ids):
        clusters.setdefault(cid, []).append(float(d))

    cluster_keys = sorted(clusters.keys())
    k = len(cluster_keys)
    rng = np.random.default_rng(seed)
    boot_means = []
    for _ in range(n_boot):
        sampled_keys = rng.choice(cluster_keys, size=k, replace=True)
        pooled = [val for ck in sampled_keys for val in clusters[ck]]
        boot_means.append(float(np.mean(pooled)))

    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    obs_mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    cohens_dz = obs_mean / sd if sd > 0 else 0.0
    return {
        "mean_diff_b_minus_a": round(obs_mean, 4),
        "ci_95_low": round(float(lo), 4),
        "ci_95_high": round(float(hi), 4),
        "cohens_dz": round(cohens_dz, 4),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def mcnemar_paired_test(succ_b: list[bool], succ_a: list[bool]) -> dict[str, Any]:
    """McNemar's test on paired strict-success outcomes (B vs A)."""
    b_only = sum(1 for b, a in zip(succ_b, succ_a) if b and not a)
    a_only = sum(1 for b, a in zip(succ_b, succ_a) if a and not b)
    both = sum(1 for b, a in zip(succ_b, succ_a) if b and a)
    neither = sum(1 for b, a in zip(succ_b, succ_a) if not b and not a)
    n_disc = b_only + a_only
    if n_disc == 0:
        pval = 1.0
        chi2 = 0.0
    else:
        chi2 = ((abs(b_only - a_only) - 1) ** 2) / n_disc if n_disc >= 25 else ((b_only - a_only) ** 2) / n_disc
        pval = float(stats.binomtest(b_only, n_disc, 0.5).pvalue)
    return {
        "both_pass": both,
        "b_only_pass": b_only,
        "a_only_pass": a_only,
        "both_fail": neither,
        "chi2_approx": round(float(chi2), 4),
        "exact_binomial_p_value": round(pval, 6),
    }


def paired_continuous_test(values_b: list[float], values_a: list[float]) -> dict[str, Any]:
    b = np.asarray(values_b, dtype=float)
    a = np.asarray(values_a, dtype=float)
    diffs = b - a
    if np.all(diffs == diffs[0]):
        return {"t_stat": 0.0, "t_p_value": 1.0, "wilcoxon_p_value": 1.0}
    t_stat, t_p = stats.ttest_rel(b, a)
    try:
        _, w_p = stats.wilcoxon(diffs)
    except Exception:
        w_p = 1.0
    return {
        "t_stat": round(float(t_stat), 4),
        "t_p_value": round(float(t_p), 6) if math.isfinite(float(t_p)) else 1.0,
        "wilcoxon_p_value": round(float(w_p), 6) if math.isfinite(float(w_p)) else 1.0,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values across category comparisons."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    prev_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * p)
        adj = max(prev_max, adj)
        prev_max = adj
        adjusted[k] = round(adj, 6)
    return adjusted


def determine_verdict(
    strict_diff_pp: float,
    ci_excludes_zero: bool,
    crit_rate_b: float,
    crit_rate_a: float,
) -> str:
    """Apply pre-registered benchmark verdict rules."""
    if strict_diff_pp >= 3.0 and ci_excludes_zero and crit_rate_b <= crit_rate_a:
        return "INTEGRATION CLEARLY IMPROVES PERFORMANCE"
    if strict_diff_pp <= -3.0 and ci_excludes_zero:
        return "INTEGRATION DEGRADES PERFORMANCE"
    if crit_rate_b > crit_rate_a + 0.03:
        return "INTEGRATION IMPROVES SOME DIMENSIONS BUT DEGRADES OTHERS"
    if abs(strict_diff_pp) < 3.0 and ci_excludes_zero is False:
        return "NO MATERIAL DIFFERENCE"
    return "INCONCLUSIVE"
