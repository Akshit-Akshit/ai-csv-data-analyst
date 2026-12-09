"""
Typed Exception Hierarchy for AI CSV Data Analyst.
"""

from __future__ import annotations

from typing import Any


class AnalystError(Exception):
    """Base exception for all AI CSV Data Analyst errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class IngestionError(AnalystError):
    """Raised when CSV ingestion fails or encounters an unrecoverable structural error."""


class ValidationError(AnalystError):
    """Raised when input, parameter, or result validation fails."""


class BlueprintError(AnalystError):
    """Raised when blueprint loading, matching, or registration fails."""


class StatisticalError(AnalystError):
    """Raised when a statistical computation cannot be validly performed."""


class OrchestrationError(AnalystError):
    """Raised when workflow planning, dependency resolution, or execution fails."""


class LLMError(AnalystError):
    """Raised when local LLM communication or structured output parsing fails."""
