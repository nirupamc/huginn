"""Trace record model.

A ``TraceRecord`` captures everything that happened during one Step of an
agent Run.  Most fields are optional in M0A because the execution loop has
not been built yet — they will be populated by the engine in M0B+.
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
    """Immutable record of a single agent step.

    Fields marked as optional will be populated by the M0B agent loop.
    """

    # Identity
    id: str = Field(default_factory=_new_id, description="Unique trace record ID")
    task_id: str = Field(..., description="ID of the parent Task")
    run_id: str = Field(..., description="ID of the parent Run")
    step_number: int = Field(..., ge=1, description="1-based step index within the Run")
    timestamp: datetime = Field(default_factory=_now, description="UTC time of record creation")

    # Model interaction (populated in M0B)
    model_input: Optional[list[dict[str, Any]]] = Field(
        default=None,
        description="Serialised messages sent to the model",
    )
    model_output: Optional[str] = Field(
        default=None,
        description="Raw text content returned by the model",
    )
    parsed_action: Optional[dict[str, Any]] = Field(
        default=None,
        description="Parsed action dict (type + fields) extracted from model output",
    )

    # Tool execution (populated in M0B when action type is TOOL)
    tool_name: Optional[str] = Field(default=None, description="Name of the invoked tool")
    tool_arguments: Optional[dict[str, Any]] = Field(
        default=None, description="Arguments passed to the tool"
    )
    tool_result: Optional[str] = Field(
        default=None, description="String output from a successful tool execution"
    )
    tool_error: Optional[str] = Field(
        default=None, description="Error message from a failed tool execution"
    )

    # Performance
    latency_ms: Optional[float] = Field(
        default=None,
        description="Total step latency in milliseconds (model call + tool execution)",
    )

    model_config = {"frozen": True}
