"""Blueprint Discovery and Matching."""

from __future__ import annotations

import re

from ai_csv_data_analyst.blueprints.blueprint_schemas import BlueprintSpec


def match_blueprints(
    query: str,
    specs: list[BlueprintSpec],
    top_k: int = 5,
) -> list[BlueprintSpec]:
    """Rank blueprints against a natural-language query using keyword & intent overlap."""
    tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
    scored: list[tuple[float, BlueprintSpec]] = []

    for spec in specs:
        haystack = " ".join(
            [
                spec.blueprint_id.replace("_", " "),
                spec.name,
                spec.category.replace("_", " "),
                spec.description,
                spec.purpose,
                " ".join(spec.supported_questions),
            ]
        ).lower()
        hay_tokens = set(re.findall(r"[a-z0-9_]+", haystack))
        overlap = len(tokens & hay_tokens)
        # Boost exact phrase matches in supported_questions
        phrase_boost = sum(2.0 for q in spec.supported_questions if any(w in query.lower() for w in q.lower().split() if len(w) > 3))
        score = overlap + phrase_boost * 0.25
        scored.append((score, spec))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [spec for _, spec in scored[:top_k]]
