"""Trace record model — M1 update.

M1 additions (all Optional for backwards compatibility):
    tool_error_code      — standardised ToolErrorCode string
    tool_attempt_count   — number of executor attempts made
    tool_total_latency_ms — total latency across all attempts (from executor)

All M0 fields are preserved unchanged.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


class TraceRecord(BaseModel):
    """Immutable record of a single agent step."""

    # Identity
    id: str = Field(default_factory=_new_id)
    task_id: str = Field(...)
    run_id: str = Field(...)
    step_number: int = Field(..., ge=1)
    timestamp: datetime = Field(default_factory=_now)

    # Model interaction
    model_input: Optional[list[dict[str, Any]]] = Field(default=None)
    model_output: Optional[str] = Field(default=None)
    parsed_action: Optional[dict[str, Any]] = Field(default=None)

    # Tool execution — M0 fields
    tool_name: Optional[str] = Field(default=None)
    tool_arguments: Optional[dict[str, Any]] = Field(default=None)
    tool_result: Optional[str] = Field(default=None)
    tool_error: Optional[str] = Field(default=None)

    # Tool execution — M1 additions
    tool_error_code: Optional[str] = Field(
        default=None,
        description="Standardised error code (ToolErrorCode value)",
    )
    tool_attempt_count: Optional[int] = Field(
        default=None,
        description="Number of executor attempts for this tool call",
    )
    tool_total_latency_ms: Optional[float] = Field(
        default=None,
        description="Total executor latency across all attempts in milliseconds",
    )
    # Tool execution — M2 additions (used for context reconstruction)
    tool_success: Optional[bool] = Field(
        default=None,
        description="Whether the tool action succeeded (True/False) or unknown (None)",
    )

    # Step performance
    latency_ms: Optional[float] = Field(default=None)

    model_config = {"frozen": True}
