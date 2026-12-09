"""Structured Blueprint Specification Schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class BlueprintParameter:
    name: str
    param_type: str  # "column", "column_list", "float", "int", "str", "bool"
    required: bool = True
    default: Any = None
    allowed_values: tuple[Any, ...] = ()
    description: str = ""


@dataclass
class BlueprintSpec:
    """Versioned, self-describing analytical procedure specification."""

    blueprint_id: str
    name: str
    version: str
    category: str
    description: str
    purpose: str
    supported_questions: list[str] = field(default_factory=list)
    supported_variable_types: list[str] = field(default_factory=list)
    min_sample_size: int = 1
    required_columns: dict[str, str] = field(default_factory=dict)  # param_name -> role ("numeric", "categorical", "any")
    assumptions: list[str] = field(default_factory=list)
    parameters: list[BlueprintParameter] = field(default_factory=list)
    execution_function_name: str = ""
    execution_fn: Callable[..., Any] | None = field(default=None, repr=False)
    output_schema: dict[str, str] = field(default_factory=dict)
    validation_rules: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    failure_conditions: list[str] = field(default_factory=list)
    interpretation_guidance: str = ""
    complexity: str = "low"
    estimated_resource_usage: str = "low"

    def to_compact_dict(self) -> dict[str, Any]:
        """Compact representation for SLM blueprint selection prompts."""
        return {
            "blueprint_id": self.blueprint_id,
            "name": self.name,
            "category": self.category,
            "purpose": self.purpose,
            "required_columns": self.required_columns,
            "min_sample_size": self.min_sample_size,
            "parameters": [
                {
                    "name": p.name,
                    "type": p.param_type,
                    "required": p.required,
                    "default": p.default,
                }
                for p in self.parameters
            ],
        }


@dataclass
class BlueprintApplicabilityResult:
    applicable: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
