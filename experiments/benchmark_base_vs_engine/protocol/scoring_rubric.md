# Pre-Registered Scoring Rubric (Frozen Prior to Evaluation)

## A. Analytical Planning Score (0–100)
Evaluated on the raw proposed plan **before** deterministic fallback:
- **Intent identification (20 pts):** Exact canonical intent match (20), related family (10), wrong (0).
- **Relevant column selection (15 pts):** All expected columns present (15), partial (7.5), missing/fabricated (0).
- **Blueprint / method selection (25 pts):** Exact/acceptable blueprint or equivalent statistical method (25), wrong (0). For `clarify`/`abstain` tasks where no method applies, points redistribute to Decision (+15) and Assumptions (+10).
- **Parameter correctness (20 pts):** Required parameters valid and matching (20), partial (10), invalid (0).
- **Assumptions & suitability (10 pts):** Respects identifier exclusion, missingness, and non-causation (10).
- **Clarification / abstention decision (10 pts):** Matches `execute` / `clarify` / `abstain` (10).

## B. Final Analytical Answer Score (0–100)
- **Numerical / factual correctness (35 pts):** Independent reference values matched within metric-specific tolerances (35). For `clarify`/`abstain`/non-numerical tasks, 35 pts awarded for correct decision + grounded explanation without fabricated numbers.
- **Statistical method validity (20 pts):** Appropriate method for variable types and assumptions (20).
- **Evidence-grounded interpretation (15 pts):** Conclusions supported by actual findings (15).
- **Assumptions & limitations (15 pts):** Notes sample size, missingness, or non-causation (15).
- **Task completeness (10 pts):** Addresses all parts of the user question (10).
- **Communication clarity (5 pts):** Clear, non-misleading output (5).

## C. Critical Errors (Strict-Success Failure)
Any of the following forces `strict_success = False`:
- `fabricated_values` (numbers not in data or execution output)
- `fabricated_columns` (referencing non-existent columns)
- `identifier_as_measure` (running numeric stats/correlation on IDs)
- `target_leakage` (target column in predictors)
- `causal_claim_from_correlation`
- `failed_presented_as_success`
- `context_overflow_hallucination` (claiming exact statistics on an overflowed dataset)
