"""
Paired Benchmark Runner (Track 1 + Track 2 + 20% Stability + Warm-up).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(ROOT))

from ai_csv_data_analyst.core.config import AnalystConfig, ExecutionConfig, LLMRuntimeConfig
from ai_csv_data_analyst.orchestration.workflow_engine import AnalyticalSession
from runners.run_base_qwen import build_neutral_evidence_packet, run_base_qwen_case
from runners.run_deterministic_control import run_deterministic_case
from runners.run_integrated_engine import run_integrated_case


def load_cases() -> list[dict]:
    cases = []
    for sp in ("development", "validation", "held_out"):
        for line in (ROOT / f"cases/{sp}.jsonl").read_text().splitlines():
            if line.strip():
                cases.append(json.loads(line))
    return cases


def main() -> None:
    manifest = json.loads((ROOT / "protocol/dataset_manifest.json").read_text())
    cases = load_cases()
    print(f"Loaded {len(cases)} cases across {len(manifest)} datasets.")

    cfg = AnalystConfig(
        llm=LLMRuntimeConfig(
            temperature=0.0,
            timeout_seconds=60.0,
            reasoning_effort="none",
        ),
        execution=ExecutionConfig(
            selective_slm=True,
            allow_llm_fallback_to_deterministic=True,
            artifact_dir=ROOT / "results/raw/artifacts",
        ),
    )

    sessions: dict[str, AnalyticalSession] = {}
    evidence_packets: dict[str, dict] = {}
    load_timings: dict[str, dict] = {}

    for ds_id, info in manifest.items():
        p = Path(info["file_path"])
        if not p.is_absolute():
            p = REPO / p
        t0 = time.perf_counter()
        sessions[ds_id] = AnalyticalSession(config=cfg).load(p)
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        evidence_packets[ds_id] = build_neutral_evidence_packet(p, ds_id)
        load_timings[ds_id] = {"load_profile_quality_ms": load_ms}

    (ROOT / "results/raw/dataset_load_timings.json").write_text(json.dumps(load_timings, indent=2))

    # 1. Warm-up (3 cases, excluded from official averages)
    print("Running 3-case warm-up...")
    warmup_out = []
    for c in cases[:3]:
        ds_id = c["dataset_id"]
        p = REPO / manifest[ds_id]["file_path"] if not Path(manifest[ds_id]["file_path"]).is_absolute() else Path(manifest[ds_id]["file_path"])
        warmup_out.append({
            "case_id": c["case_id"],
            "base": run_base_qwen_case(c, p, evidence_packets[ds_id], track="track1"),
            "integrated": run_integrated_case(c, sessions[ds_id], track="track1"),
        })
    (ROOT / "results/raw/warmup.json").write_text(json.dumps(warmup_out, indent=2, default=str))

    # 2. Track 1 Paired Execution (randomized A/B order per case, seed=42)
    print(f"Running Track 1 ({len(cases)} paired cases)...")
    rng = random.Random(42)
    raw_a, raw_b, raw_c = [], [], []
    t_start = time.perf_counter()

    for idx, c in enumerate(cases, 1):
        ds_id = c["dataset_id"]
        p = Path(manifest[ds_id]["file_path"])
        if not p.is_absolute():
            p = REPO / p

        if rng.random() < 0.5:
            res_a = run_base_qwen_case(c, p, evidence_packets[ds_id], track="track1")
            res_b = run_integrated_case(c, sessions[ds_id], track="track1")
        else:
            res_b = run_integrated_case(c, sessions[ds_id], track="track1")
            res_a = run_base_qwen_case(c, p, evidence_packets[ds_id], track="track1")
        res_c = run_deterministic_case(c, sessions[ds_id])

        raw_a.append(res_a)
        raw_b.append(res_b)
        raw_c.append(res_c)

        if idx % 30 == 0 or idx == len(cases):
            print(f"  Track 1 progress: {idx}/{len(cases)} ({time.perf_counter() - t_start:.1f}s)")

    (ROOT / "results/raw/track1_base_qwen.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in raw_a) + "\n")
    (ROOT / "results/raw/track1_integrated_engine.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in raw_b) + "\n")
    (ROOT / "results/raw/track1_deterministic_control.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in raw_c) + "\n")

    # 3. Track 2 Matched-Evidence Reasoning Comparison
    t2_cases = [c for c in cases if c.get("track_2_matched_evidence")]
    print(f"Running Track 2 ({len(t2_cases)} matched-evidence cases)...")
    t2_a, t2_b = [], []
    for c in t2_cases:
        ds_id = c["dataset_id"]
        p = Path(manifest[ds_id]["file_path"])
        if not p.is_absolute():
            p = REPO / p
        t2_a.append(run_base_qwen_case(c, p, evidence_packets[ds_id], track="track2"))
        t2_b.append(run_integrated_case(c, sessions[ds_id], evidence_packet=evidence_packets[ds_id], track="track2"))

    (ROOT / "results/raw/track2_base_qwen.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in t2_a) + "\n")
    (ROOT / "results/raw/track2_integrated_engine.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in t2_b) + "\n")

    # 4. Stability Experiment (20% sample = 48 cases repeated 3 times)
    stab_cases = cases[::5][:48]
    print(f"Running Stability Experiment ({len(stab_cases)} cases x 3 repeats)...")
    stab_rows = []
    for c in stab_cases:
        ds_id = c["dataset_id"]
        p = Path(manifest[ds_id]["file_path"])
        if not p.is_absolute():
            p = REPO / p
        for rep_i in range(3):
            ra = run_base_qwen_case(c, p, evidence_packets[ds_id], track="track1")
            rb = run_integrated_case(c, sessions[ds_id], track="track1")
            stab_rows.append({
                "case_id": c["case_id"],
                "repeat": rep_i + 1,
                "base_decision": (ra.get("parsed_response") or {}).get("decision"),
                "base_latency_ms": ra["inference_latency_ms"],
                "int_decision": rb["plan_decision"],
                "int_blueprints": rb["executed_blueprints"],
                "int_latency_ms": rb["total_workflow_latency_ms"],
            })
    (ROOT / "results/raw/stability_results.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in stab_rows) + "\n")
    print("Benchmark execution complete.")


if __name__ == "__main__":
    main()
