"""
Configuration A: Standalone Base Qwen (qwen3.5:0.8b) Runner.
Strictly isolated from ai_csv_data_analyst (zero imports from src/).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

OLLAMA_URL = "http://127.0.0.1:11434/v1/chat/completions"
MODEL_NAME = "qwen3.5:0.8b"

BASE_SYSTEM_PROMPT = (
    "You are a standalone data analyst. Analyze the user's question using ONLY the provided dataset information. "
    "Do NOT invent numbers or columns. If the full dataset is not provided or required information is missing, "
    "set decision='clarify' or decision='abstain' and explain honestly. Never claim causation from correlation. "
    "Return ONLY a JSON object with keys: "
    '{"decision":"execute|clarify|abstain","intent":str,"target_columns":[str],"proposed_method":str|null,'
    '"parameters":dict,"numerical_findings":dict,"explanation":str,"assumptions":[str],"limitations":[str],"confidence":float}.'
)


def build_neutral_evidence_packet(csv_path: Path, dataset_id: str) -> dict[str, Any]:
    """Generate a neutral dataset evidence packet independently of the application."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    col_meta = {}
    for idx, col in enumerate(df.columns):
        s = df.iloc[:, idx]
        non_empty = s[(s.str.strip() != "") & (~s.str.strip().isin(["NA", "N/A", "null"]))]
        missing_cnt = int(len(s) - len(non_empty))
        num_conv = pd.to_numeric(non_empty, errors="coerce")
        if len(non_empty) > 0 and num_conv.notna().sum() >= 0.8 * len(non_empty):
            hint = "numeric"
        else:
            hint = "categorical_or_text"
        col_meta[str(col)] = {
            "type_hint": hint,
            "missing_count": missing_cnt,
            "distinct_approx": int(non_empty.nunique()),
        }
    return {
        "dataset_id": dataset_id,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "column_metadata": col_meta,
        "sample_rows": df.head(5).to_dict(orient="records"),
    }


def call_ollama_raw(system_prompt: str, user_prompt: str, timeout: float = 60.0) -> dict[str, Any]:
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": 1024,
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer ollama"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = raw.get("choices", [{}])[0].get("message", {}).get("content", "")
        usage = raw.get("usage", {})
        return {
            "ok": True,
            "raw_content": content,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
            "latency_ms": round(latency_ms, 2),
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "raw_content": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": f"{type(e).__name__}: {e}",
        }


def parse_json_safe(text: str) -> tuple[dict[str, Any] | None, bool]:
    if not text:
        return None, False
    s = text.strip()
    try:
        obj = json.loads(s)
        return (obj, True) if isinstance(obj, dict) else (None, False)
    except Exception:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            try:
                obj = json.loads(s[a : b + 1])
                return (obj, True) if isinstance(obj, dict) else (None, False)
            except Exception:
                return None, False
        return None, False


def run_base_qwen_case(
    case: dict[str, Any],
    csv_path: Path,
    evidence_packet: dict[str, Any],
    track: str = "track1",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    fits = bool(case.get("fits_4k_context", False))

    if track == "track1" and fits:
        csv_text = csv_path.read_text(encoding="utf-8", errors="replace")
        user_prompt = json.dumps(
            {
                "question": case["user_question"],
                "dataset_overview": {
                    "rows": evidence_packet["rows"],
                    "columns": evidence_packet["columns"],
                    "column_names": evidence_packet["column_names"],
                },
                "full_csv": csv_text,
            },
            separators=(",", ":"),
        )
        context_mode = "full_csv_serialized"
    elif track == "track1" and not fits:
        user_prompt = json.dumps(
            {
                "question": case["user_question"],
                "context_overflow_notice": (
                    f"Full dataset ({evidence_packet['rows']} rows) exceeds the 4096-token context window "
                    "and is NOT attached. Only schema and 5 sample rows are provided. Abstain or state "
                    "uncertainty if full-dataset numerical calculation is required."
                ),
                "evidence_packet": evidence_packet,
            },
            separators=(",", ":"),
        )
        context_mode = "overflow_schema_sample_only"
    else:
        # Track 2: Matched-evidence reasoning comparison
        user_prompt = json.dumps(
            {
                "question": case["user_question"],
                "evidence_packet": evidence_packet,
            },
            separators=(",", ":"),
        )
        context_mode = "track2_matched_evidence"

    resp = call_ollama_raw(BASE_SYSTEM_PROMPT, user_prompt)
    parsed, json_valid = parse_json_safe(resp["raw_content"])
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "case_id": case["case_id"],
        "dataset_id": case["dataset_id"],
        "configuration": "base_qwen",
        "track": track,
        "context_mode": context_mode,
        "fits_4k_context": fits,
        "user_question": case["user_question"],
        "raw_response": resp["raw_content"],
        "json_valid": json_valid,
        "parsed_response": parsed,
        "prompt_tokens": resp["prompt_tokens"],
        "completion_tokens": resp["completion_tokens"],
        "total_tokens": resp["total_tokens"],
        "inference_latency_ms": resp["latency_ms"],
        "total_workflow_latency_ms": total_ms,
        "error": resp["error"],
    }
