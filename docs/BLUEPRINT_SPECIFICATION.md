# Blueprint Specification — AI CSV Data Analyst

## 1. Blueprint Contract

Every analytical blueprint is a structured, versioned specification (`BlueprintSpec`) registered in `BlueprintRegistry` and bound to a deterministic Python execution function.

### Required Fields
- `blueprint_id`: Unique snake_case identifier (e.g. `descriptive_stats_numeric`).
- `name`: Human-readable title.
- `version`: Semantic version string (e.g. `1.0.0`).
- `category`: Domain category (`descriptive_statistics`, `data_quality`, `distributions`, `correlation`, `outliers`, `probability`, `hypothesis_testing`, `regression`, `visualization`).
- `description` & `purpose`: Clear explanation of what the procedure computes and why.
- `supported_questions`: Natural-language intent patterns / question types.
- `supported_variable_types`: Allowed `SemanticRole` / `PhysicalType` combinations.
- `prerequisites` & `required_columns`: Minimum sample size, column count, and role constraints.
- `assumptions`: Statistical assumptions checked before/during execution.
- `parameters` & `defaults`: Configurable parameters with types, bounds, and defaults.
- `execution_function`: Registered callable reference (never arbitrary code).
- `output_schema`: Expected keys and types in the result payload.
- `validation_rules`: Deterministic post-execution checks (sample size, denominators, ranges).
- `limitations` & `failure_conditions`: When the method is invalid or inconclusive.
- `interpretation_guidance`: Guidance for explaining results to non-technical users.
- `complexity` & `estimated_resource_usage`: `low` / `medium` / `high`.

## 2. Adding a New Blueprint

1. Implement the deterministic computation function in `statistics/`, `analytics/`, `quality/`, or `visualization/`.
2. Define its `BlueprintSpec` (in code or JSON/YAML under `blueprints/<category>/`) referencing the registered function key.
3. Register it in `BlueprintRegistry` and add unit + statistical correctness tests in `tests/blueprints/`.
