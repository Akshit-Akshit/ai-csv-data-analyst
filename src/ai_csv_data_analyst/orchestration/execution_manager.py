"""Controlled Blueprint Execution Manager with Caching, Config Propagation, and Timing."""

from __future__ import annotations

import inspect
import time
import uuid
from typing import Any

import pandas as pd

from ai_csv_data_analyst.blueprints.blueprint_registry import BlueprintRegistry
from ai_csv_data_analyst.blueprints.blueprint_validator import (
    validate_blueprint_applicability,
    validate_blueprint_parameters,
)
from ai_csv_data_analyst.config import ProfilingConfig
from ai_csv_data_analyst.core.exceptions import ValidationError
from ai_csv_data_analyst.core.execution_context import ExecutionContext
from ai_csv_data_analyst.core.schemas import (
    AnalysisResult,
    ExecutionStatus,
    ValidationReport,
    ValidationStatus,
)
from ai_csv_data_analyst.memory.result_cache import ResultCache
from ai_csv_data_analyst.orchestration.result_validator import validate_analysis_result
from ai_csv_data_analyst.profiler import DatasetProfile


def _failed_result(
    blueprint_id: str,
    procedure_name: str,
    version: str,
    parameters: dict[str, Any],
    errors: list[str],
    val_status: ValidationStatus = ValidationStatus.INVALID,
) -> AnalysisResult:
    return AnalysisResult(
        analysis_id=uuid.uuid4().hex[:12],
        procedure_name=procedure_name,
        blueprint_id=blueprint_id,
        blueprint_version=version,
        status=ExecutionStatus.FAILED,
        input_references=parameters,
        parameters=parameters,
        sample_size=0,
        outputs={},
        validation=ValidationReport(
            status=val_status,
            calculation_valid=False,
            method_applicable=val_status != ValidationStatus.NOT_APPLICABLE,
            errors=errors,
        ),
        errors=errors,
    )


def execute_blueprint(
    blueprint_id: str,
    parameters: dict[str, Any],
    df: pd.DataFrame,
    profile: DatasetProfile,
    dataset_id: str,
    registry: BlueprintRegistry,
    result_cache: ResultCache | None = None,
    context: ExecutionContext | None = None,
    profiling_config: ProfilingConfig | None = None,
    max_retries: int = 0,
) -> AnalysisResult:
    """
    Validate applicability and parameters, check cache, execute deterministic
    blueprint function, and validate outputs.
    """
    spec = registry.get(blueprint_id)

    # 1. Applicability check
    app_check = validate_blueprint_applicability(spec, profile, parameters)
    if not app_check.applicable:
        return _failed_result(
            spec.blueprint_id,
            spec.name,
            spec.version,
            parameters,
            app_check.reasons,
            ValidationStatus.NOT_APPLICABLE,
        )

    # 2. Parameter validation & defaults (never raise unhandled ValidationError)
    try:
        resolved_params = validate_blueprint_parameters(spec, parameters)
    except ValidationError as e:
        return _failed_result(
            spec.blueprint_id,
            spec.name,
            spec.version,
            parameters,
            [e.message],
            ValidationStatus.INVALID,
        )

    # 3. Cache lookup (include profiling_config signature if provided)
    cache_params = dict(resolved_params)
    if profiling_config is not None:
        cache_params["_profiling_cfg"] = {
            "missing_tokens": profiling_config.missing_tokens,
            "per_col": sorted(profiling_config.per_column_missing_tokens.items()),
            "case_sensitive": profiling_config.case_sensitive_missing,
        }
    cache_key = ResultCache.make_key(dataset_id, spec.blueprint_id, spec.version, cache_params)
    if result_cache is not None:
        cached = result_cache.get(cache_key)
        if cached is not None:
            if context:
                context.cache_hits += 1
            return cached
        elif context:
            context.cache_misses += 1

    # 4. Deterministic execution with bounded retries and safe error capture
    assert spec.execution_fn is not None
    sig = inspect.signature(spec.execution_fn)
    call_kwargs = dict(resolved_params)
    if profiling_config is not None and "config" in sig.parameters:
        call_kwargs["config"] = profiling_config

    res: AnalysisResult | None = None
    last_exc: Exception | None = None
    t0 = time.perf_counter()
    for _attempt in range(max(1, max_retries + 1)):
        try:
            if "df" in sig.parameters or any(
                p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD and idx == 0
                for idx, p in enumerate(sig.parameters.values())
                if p.name == "df"
            ):
                res = spec.execution_fn(df, **call_kwargs)
            else:
                res = spec.execution_fn(**call_kwargs)
            last_exc = None
            break
        except Exception as e:
            last_exc = e

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if last_exc is not None or res is None:
        return _failed_result(
            spec.blueprint_id,
            spec.name,
            spec.version,
            resolved_params,
            [f"{type(last_exc).__name__}: {last_exc}" if last_exc else "Execution returned no result."],
            ValidationStatus.INVALID,
        )

    res.blueprint_id = spec.blueprint_id
    res.blueprint_version = spec.version
    res.execution_time_ms = elapsed_ms

    if context:
        context.python_execution_ms += elapsed_ms
        context.blueprints_executed.append(spec.blueprint_id)

    # 5. Post-execution validation
    validate_analysis_result(res)

    if result_cache is not None and res.status != ExecutionStatus.FAILED and res.validation.status != ValidationStatus.INVALID:
        result_cache.put(cache_key, res)

    return res
