"""Evaluate Raw Paired Benchmark Outputs and Generate Scored Summaries & Reports."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate_calibration import compute_calibration_summary
from evaluation.normalize_outputs import (
    normalize_base_record,
    normalize_deterministic_record,
    normalize_integrated_record,
)
from evaluation.score_planning import score_planning_record
from evaluation.score_results import score_final_record
from evaluation.statistical_comparison import (
    cluster_bootstrap_diff_ci,
    determine_verdict,
    holm_bonferroni,
    mcnemar_paired_test,
    paired_continuous_test,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize_latency(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.quantile(arr, 0.95)), 2),
    }


def main() -> None:
    manifest = json.loads((ROOT / "protocol/dataset_manifest.json").read_text())
    oracles = {}
    for sp in ("development", "validation", "held_out"):
        for rec in load_jsonl(ROOT / f"oracle/{sp}_oracle.jsonl"):
            oracles[rec["case_id"]] = rec
    cases = {}
    for sp in ("development", "validation", "held_out"):
        for rec in load_jsonl(ROOT / f"cases/{sp}.jsonl"):
            cases[rec["case_id"]] = rec

    raw_a = load_jsonl(ROOT / "results/raw/track1_base_qwen.jsonl")
    raw_b = load_jsonl(ROOT / "results/raw/track1_integrated_engine.jsonl")
    raw_c = load_jsonl(ROOT / "results/raw/track1_deterministic_control.jsonl")

    norm_a = [normalize_base_record(r) for r in raw_a]
    norm_b = [normalize_integrated_record(r) for r in raw_b]
    norm_c = [normalize_deterministic_record(r) for r in raw_c]

    (ROOT / "results/normalized/track1_base_qwen.jsonl").write_text("\n".join(json.dumps(x) for x in norm_a) + "\n")
    (ROOT / "results/normalized/track1_integrated_engine.jsonl").write_text("\n".join(json.dumps(x) for x in norm_b) + "\n")
    (ROOT / "results/normalized/track1_deterministic_control.jsonl").write_text("\n".join(json.dumps(x) for x in norm_c) + "\n")

    scored_a, scored_b, scored_c = [], [], []
    for na, nb, nc in zip(norm_a, norm_b, norm_c):
        cid = na["case_id"]
        ora = oracles[cid]
        c_meta = cases[cid]
        valid_cols = set(manifest[ora["dataset_id"]]["column_names"])
        is_overflow = not bool(c_meta.get("fits_4k_context", False))

        pa = score_planning_record(na, ora, valid_cols)
        pb = score_planning_record(nb, ora, valid_cols)
        fa = score_final_record(na, ora, valid_cols, is_base_overflow=is_overflow)
        fb = score_final_record(nb, ora, valid_cols, is_base_overflow=False)
        fc = score_final_record(nc, ora, valid_cols, is_base_overflow=False)

        scored_a.append({**na, **pa, **fa, "split": c_meta["split"], "task_category": ora["task_category"]})
        scored_b.append({**nb, **pb, **fb, "split": c_meta["split"], "task_category": ora["task_category"]})
        scored_c.append({**nc, **fc, "split": c_meta["split"], "task_category": ora["task_category"]})

    (ROOT / "results/scored/track1_base_qwen_scored.jsonl").write_text("\n".join(json.dumps(x) for x in scored_a) + "\n")
    (ROOT / "results/scored/track1_integrated_scored.jsonl").write_text("\n".join(json.dumps(x) for x in scored_b) + "\n")
    (ROOT / "results/scored/track1_deterministic_scored.jsonl").write_text("\n".join(json.dumps(x) for x in scored_c) + "\n")

    # Track 2 scoring
    t2_a_raw = load_jsonl(ROOT / "results/raw/track2_base_qwen.jsonl")
    t2_b_raw = load_jsonl(ROOT / "results/raw/track2_integrated_engine.jsonl")
    t2_a_norm = [normalize_base_record(r) for r in t2_a_raw]
    t2_b_norm = [normalize_integrated_record(r) for r in t2_b_raw]
    t2_a_scored, t2_b_scored = [], []
    for na, nb in zip(t2_a_norm, t2_b_norm):
        ora = oracles[na["case_id"]]
        valid_cols = set(manifest[ora["dataset_id"]]["column_names"])
        t2_a_scored.append({**na, **score_planning_record(na, ora, valid_cols)})
        t2_b_scored.append({**nb, **score_planning_record(nb, ora, valid_cols)})

    # Statistical comparisons (Track 1: B vs A)
    cluster_ids = [r["dataset_id"] for r in scored_a]
    ans_b = [r["answer_score"] for r in scored_b]
    ans_a = [r["answer_score"] for r in scored_a]
    plan_b = [r["planning_score"] for r in scored_b]
    plan_a = [r["planning_score"] for r in scored_a]
    succ_b = [1.0 if r["strict_success"] else 0.0 for r in scored_b]
    succ_a = [1.0 if r["strict_success"] else 0.0 for r in scored_a]

    boot_ans = cluster_bootstrap_diff_ci(ans_b, ans_a, cluster_ids)
    boot_plan = cluster_bootstrap_diff_ci(plan_b, plan_a, cluster_ids)
    boot_succ = cluster_bootstrap_diff_ci(succ_b, succ_a, cluster_ids)
    mcnemar = mcnemar_paired_test([bool(x) for x in succ_b], [bool(x) for x in succ_a])
    cont_ans = paired_continuous_test(ans_b, ans_a)
    cont_plan = paired_continuous_test(plan_b, plan_a)

    # Category-level Holm-Bonferroni
    cat_pvals = {}
    cat_summary = {}
    cats = sorted({r["task_category"] for r in scored_a})
    for cat in cats:
        idx_c = [i for i, r in enumerate(scored_a) if r["task_category"] == cat]
        ba = [scored_a[i]["answer_score"] for i in idx_c]
        bb = [scored_b[i]["answer_score"] for i in idx_c]
        sa = [scored_a[i]["strict_success"] for i in idx_c]
        sb = [scored_b[i]["strict_success"] for i in idx_c]
        pt = paired_continuous_test(bb, ba)
        cat_pvals[cat] = pt["t_p_value"]
        cat_summary[cat] = {
            "n": len(idx_c),
            "base_answer_mean": round(float(np.mean(ba)), 2),
            "integrated_answer_mean": round(float(np.mean(bb)), 2),
            "base_strict_rate": round(sum(sa) / len(idx_c), 4),
            "integrated_strict_rate": round(sum(sb) / len(idx_c), 4),
            "raw_p": pt["t_p_value"],
        }
    adj_p = holm_bonferroni(cat_pvals)
    for cat, ap in adj_p.items():
        cat_summary[cat]["holm_adjusted_p"] = ap

    crit_rate_a = sum(1 for r in scored_a if r["critical_errors"]) / len(scored_a)
    crit_rate_b = sum(1 for r in scored_b if r["critical_errors"]) / len(scored_b)
    strict_diff_pp = (sum(succ_b) - sum(succ_a)) / len(succ_a) * 100.0
    verdict = determine_verdict(strict_diff_pp, boot_succ["excludes_zero"], crit_rate_b, crit_rate_a)

    def cohort_stats(recs: list[dict]) -> dict[str, Any]:
        num_recs = [r for r in recs if r.get("numerical_applicable")]
        clar_recs = [r for r in recs if oracles[r["case_id"]]["expected_decision"] == "clarify"]
        abst_recs = [r for r in recs if oracles[r["case_id"]]["expected_decision"] == "abstain"]
        return {
            "n": len(recs),
            "mean_planning_score": round(float(np.mean([r["planning_score"] for r in recs])), 2) if "planning_score" in recs[0] else None,
            "mean_answer_score": round(float(np.mean([r["answer_score"] for r in recs])), 2),
            "strict_success_rate": round(sum(1 for r in recs if r["strict_success"]) / len(recs), 4),
            "numerical_correctness_rate": round(sum(1 for r in num_recs if r["numerical_passed"]) / max(1, len(num_recs)), 4),
            "numerical_n": len(num_recs),
            "critical_error_rate": round(sum(1 for r in recs if r["critical_errors"]) / len(recs), 4),
            "false_abstention_rate": round(sum(1 for r in recs if r["false_abstention"]) / len(recs), 4),
            "false_execution_rate": round(sum(1 for r in recs if r["false_execution"]) / len(recs), 4),
            "clarification_acc": round(sum(1 for r in clar_recs if r["strict_success"]) / max(1, len(clar_recs)), 4),
            "abstention_acc": round(sum(1 for r in abst_recs if r["strict_success"]) / max(1, len(abst_recs)), 4),
            "total_tokens": sum(r["total_tokens"] for r in recs),
            "avg_tokens": round(sum(r["total_tokens"] for r in recs) / len(recs), 1),
            "median_tokens": round(float(np.median([r["total_tokens"] for r in recs])), 1),
            "slm_invocation_rate": round(sum(1 for r in recs if r.get("slm_invoked")) / len(recs), 4),
            "inference_latency_ms": summarize_latency([r["inference_latency_ms"] for r in recs]),
            "workflow_latency_ms": summarize_latency([r["total_workflow_latency_ms"] for r in recs]),
        }

    # Stability summary
    stab_rows = load_jsonl(ROOT / "results/raw/stability_results.jsonl")
    by_cid_stab = defaultdict(list)
    for sr in stab_rows:
        by_cid_stab[sr["case_id"]].append(sr)
    base_consistent = sum(1 for cid, rows in by_cid_stab.items() if len({r["base_decision"] for r in rows}) == 1)
    int_consistent = sum(1 for cid, rows in by_cid_stab.items() if len({(r["int_decision"], tuple(r["int_blueprints"])) for r in rows}) == 1)

    summary = {
        "verdict": verdict,
        "overall": {
            "base_qwen": cohort_stats(scored_a),
            "integrated_engine": cohort_stats(scored_b),
            "deterministic_control": cohort_stats(scored_c),
        },
        "fits_4k_cohort": {
            "base_qwen": cohort_stats([r for r in scored_a if r["fits_4k_context"]]),
            "integrated_engine": cohort_stats([r for r in scored_b if r["fits_4k_context"]]),
        },
        "large_dataset_cohort": {
            "base_qwen": cohort_stats([r for r in scored_a if not r["fits_4k_context"]]),
            "integrated_engine": cohort_stats([r for r in scored_b if not r["fits_4k_context"]]),
        },
        "held_out_split": {
            "base_qwen": cohort_stats([r for r in scored_a if r["split"] == "held_out"]),
            "integrated_engine": cohort_stats([r for r in scored_b if r["split"] == "held_out"]),
            "deterministic_control": cohort_stats([r for r in scored_c if r["split"] == "held_out"]),
        },
        "track2_matched_evidence": {
            "n": len(t2_a_scored),
            "base_mean_planning_score": round(float(np.mean([r["planning_score"] for r in t2_a_scored])), 2),
            "integrated_raw_mean_planning_score": round(float(np.mean([r["planning_score"] for r in t2_b_scored])), 2),
            "base_method_match_rate": round(sum(1 for r in t2_a_scored if r["method_match"]) / len(t2_a_scored), 4),
            "integrated_raw_method_match_rate": round(sum(1 for r in t2_b_scored if r["method_match"]) / len(t2_b_scored), 4),
        },
        "statistical_comparison": {
            "bootstrap_answer_score_diff": boot_ans,
            "bootstrap_planning_score_diff": boot_plan,
            "bootstrap_strict_success_diff": boot_succ,
            "mcnemar_strict_success": mcnemar,
            "paired_answer_test": cont_ans,
            "paired_planning_test": cont_plan,
        },
        "by_category": cat_summary,
        "calibration_base_qwen": compute_calibration_summary(scored_a),
        "stability_20pct_3x": {
            "cases": len(by_cid_stab),
            "base_decision_consistency": round(base_consistent / max(1, len(by_cid_stab)), 4),
            "integrated_plan_consistency": round(int_consistent / max(1, len(by_cid_stab)), 4),
        },
    }
    (ROOT / "results/scored/summary_metrics.json").write_text(json.dumps(summary, indent=2))
    print("Evaluation summary saved. Verdict:", verdict)


if __name__ == "__main__":
    main()
