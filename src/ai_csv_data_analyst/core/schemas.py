"""
Core Structured Result and Validation Schemas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class ExecutionStatus(str, Enum):
    """Status of an analytical procedure execution."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class ValidationStatus(str, Enum):
    """Outcome of post-execution deterministic validation."""

    VALID = "valid"
    VALID_WITH_WARNINGS = "valid_with_warnings"
    INVALID = "invalid"
    NOT_APPLICABLE = "not_applicable"


@dataclass
class ValidationReport:
    """Structured report from the deterministic result-validation layer."""

    status: ValidationStatus
    calculation_valid: bool = True
    method_applicable: bool = True
    assumptions_satisfied: bool = True
    evidence_strength: str = "moderate"  # none, weak, moderate, strong
    checks_passed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "calculation_valid": self.calculation_valid,
            "method_applicable": self.method_applicable,
            "assumptions_satisfied": self.assumptions_satisfied,
            "evidence_strength": self.evidence_strength,
            "checks_passed": list(self.checks_passed),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


@dataclass
class AnalysisResult:
    """
    Universal structured result returned by every deterministic analytical
    procedure and blueprint execution.
    """

    analysis_id: str
    procedure_name: str
    status: ExecutionStatus
    input_references: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    sample_size: int = 0
    outputs: dict[str, Any] = field(default_factory=dict)
    assumption_diagnostics: dict[str, Any] = field(default_factory=dict)
    validation: ValidationReport = field(
        default_factory=lambda: ValidationReport(status=ValidationStatus.VALID)
    )
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    blueprint_id: str | None = None
    blueprint_version: str | None = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "procedure_name": self.procedure_name,
            "blueprint_id": self.blueprint_id,
            "blueprint_version": self.blueprint_version,
            "status": self.status.value,
            "input_references": self.input_references,
            "parameters": self.parameters,
            "sample_size": self.sample_size,
            "outputs": self.outputs,
            "assumption_diagnostics": self.assumption_diagnostics,
            "validation": self.validation.to_dict(),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "execution_time_ms": round(self.execution_time_ms, 3),
            "timestamp": self.timestamp,
        }
