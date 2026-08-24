"""ToolExecutionResult and per-attempt metadata for the M1 tool system.

``ToolExecutionResult`` is what ``ToolExecutor.execute()`` returns.
It replaces the raw ``ToolResult`` at the engine boundary — ``ToolResult``
is still used internally by individual tools.

Hierarchy:
    ToolAttemptRecord   — metadata for one execution attempt
    ToolExecutionResult — aggregate outcome after all attempts
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.tools.errors import ToolErrorCode


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# Per-attempt record
# ---------------------------------------------------------------------------


class ToolAttemptRecord(BaseModel):
    """Captures what happened during one tool execution attempt."""

    attempt_number: int = Field(..., ge=1, description="1-based attempt index")
    started_at: datetime = Field(default_factory=_now)
    finished_at: Optional[datetime] = Field(default=None)
    latency_ms: Optional[float] = Field(default=None, ge=0.0)
    success: bool = Field(...)
    error_code: Optional[ToolErrorCode] = Field(default=None)
    error: Optional[str] = Field(default=None)

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Aggregate execution result
# ---------------------------------------------------------------------------


class ToolExecutionResult(BaseModel):
    """Normalised outcome returned by ``ToolExecutor.execute()``.

    This is the contract between the executor and the agent engine.
    The engine uses this to build the observation message for the model.
    """

    tool_name: str = Field(..., description="Name of the tool that was called")
    validated_arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments after Pydantic validation (or raw args if validation failed)",
    )

    # Final outcome
    success: bool = Field(..., description="True if at least one attempt succeeded")
    output: Optional[str] = Field(default=None, description="Tool output on success")
    error: Optional[str] = Field(default=None, description="Final error message on failure")
    error_code: Optional[ToolErrorCode] = Field(
        default=None, description="Standardized error classification"
    )
    retryable: bool = Field(
        default=False,
        description="Whether the final failure was classified as retryable",
    )

    # Attempt metadata
    attempt_count: int = Field(default=1, ge=1)
    attempts: list[ToolAttemptRecord] = Field(default_factory=list)
    total_latency_ms: Optional[float] = Field(
        default=None, ge=0.0,
        description="Sum of all attempt latencies",
    )

    # ---------------------------------------------------------------------------
    # Convenience constructors
    # ---------------------------------------------------------------------------

    @classmethod
    def ok(
        cls,
        tool_name: str,
        output: str,
        validated_arguments: dict[str, Any] | None = None,
        attempts: list[ToolAttemptRecord] | None = None,
        total_latency_ms: float | None = None,
    ) -> "ToolExecutionResult":
        """Build a successful result."""
        atts = attempts or []
        return cls(
            tool_name=tool_name,
            validated_arguments=validated_arguments or {},
            success=True,
            output=output,
            attempt_count=len(atts) if atts else 1,
            attempts=atts,
            total_latency_ms=total_latency_ms,
        )

    @classmethod
    def fail(
        cls,
        tool_name: str,
        error: str,
        error_code: ToolErrorCode,
        retryable: bool = False,
        validated_arguments: dict[str, Any] | None = None,
        attempts: list[ToolAttemptRecord] | None = None,
        total_latency_ms: float | None = None,
    ) -> "ToolExecutionResult":
        """Build a failed result."""
        atts = attempts or []
        return cls(
            tool_name=tool_name,
            validated_arguments=validated_arguments or {},
            success=False,
            error=error,
            error_code=error_code,
            retryable=retryable,
            attempt_count=len(atts) if atts else 1,
            attempts=atts,
            total_latency_ms=total_latency_ms,
        )
