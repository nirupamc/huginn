"""Telemetry event model (M5).

Relationship to existing observability structures:

* ``Step``          — logical agent reasoning/action iteration.
* ``TraceRecord``   — detailed per-step execution record (model input/output,
                      tool result fields).  Remains the authoritative record
                      of *what the model saw and produced* per step.
* ``TelemetryEvent`` — chronological operational event (M5): a lightweight,
                      ordered timeline of everything the runtime did for a
                      Run (lifecycle, model calls, tool attempts, retries,
                      memory operations, approvals, failures).

Payloads are typed via the payload models in this module and serialised to
JSON.  Sensitive values are redacted at persistence time (see
``app.telemetry.redaction``); token usage is only recorded when the provider
reports it — never estimated.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


class TelemetryEventType(str, Enum):
    """Explicit event types on the durable Run timeline."""

    # Run lifecycle
    RUN_STARTED = "RUN_STARTED"
    RUN_RESUMED = "RUN_RESUMED"
    RUN_PAUSED = "RUN_PAUSED"
    RUN_COMPLETED = "RUN_COMPLETED"
    RUN_FAILED = "RUN_FAILED"

    # Model boundary
    MODEL_CALL_STARTED = "MODEL_CALL_STARTED"
    MODEL_CALL_COMPLETED = "MODEL_CALL_COMPLETED"
    MODEL_CALL_FAILED = "MODEL_CALL_FAILED"

    # Tool boundary
    TOOL_CALL_STARTED = "TOOL_CALL_STARTED"
    TOOL_CALL_COMPLETED = "TOOL_CALL_COMPLETED"
    TOOL_CALL_FAILED = "TOOL_CALL_FAILED"
    TOOL_RETRY = "TOOL_RETRY"

    # Memory boundary (M3)
    MEMORY_RETRIEVAL_STARTED = "MEMORY_RETRIEVAL_STARTED"
    MEMORY_RETRIEVAL_COMPLETED = "MEMORY_RETRIEVAL_COMPLETED"
    MEMORY_RETRIEVAL_FAILED = "MEMORY_RETRIEVAL_FAILED"
    MEMORY_WRITE_STARTED = "MEMORY_WRITE_STARTED"
    MEMORY_WRITE_COMPLETED = "MEMORY_WRITE_COMPLETED"
    MEMORY_WRITE_FAILED = "MEMORY_WRITE_FAILED"

    # Approval gates (M4)
    APPROVAL_REQUESTED = "APPROVAL_REQUESTED"
    APPROVAL_APPROVED = "APPROVAL_APPROVED"
    APPROVAL_DENIED = "APPROVAL_DENIED"
    POLICY_DENIED = "POLICY_DENIED"

    # MCP integration (M7) — supplemental events; normal MCP tool execution
    # still emits standard TOOL_CALL_* events because MCP tools are tools.
    MCP_SERVER_DISCOVERY_STARTED = "MCP_SERVER_DISCOVERY_STARTED"
    MCP_SERVER_DISCOVERY_COMPLETED = "MCP_SERVER_DISCOVERY_COMPLETED"
    MCP_SERVER_DISCOVERY_FAILED = "MCP_SERVER_DISCOVERY_FAILED"
    MCP_TOOL_CALL_STARTED = "MCP_TOOL_CALL_STARTED"
    MCP_TOOL_CALL_COMPLETED = "MCP_TOOL_CALL_COMPLETED"
    MCP_TOOL_CALL_FAILED = "MCP_TOOL_CALL_FAILED"

    # Model routing (M8) — emitted before the first model call of a Run.
    MODEL_ROUTING_STARTED = "MODEL_ROUTING_STARTED"
    MODEL_ROUTING_COMPLETED = "MODEL_ROUTING_COMPLETED"
    MODEL_ROUTING_FAILED = "MODEL_ROUTING_FAILED"


class TelemetryEvent(BaseModel):
    """One durable operational event on a Run's timeline.

    Ordering contract: repositories assign a monotonic ``sequence`` number at
    insert time; timelines are always returned ordered by ``sequence``
    (causal insertion order).  ``timestamp`` is informational.
    """

    id: str = Field(default_factory=_new_id)
    task_id: str
    run_id: str
    step_number: Optional[int] = Field(default=None)
    event_type: TelemetryEventType
    timestamp: datetime = Field(default_factory=_now)
    duration_ms: Optional[float] = Field(default=None, ge=0.0)
    success: Optional[bool] = None
    error_code: Optional[str] = None
    payload: dict[str, Any] = Field(default_factory=dict)

    # Assigned by the repository at insert time; ignored on input.
    sequence: Optional[int] = Field(default=None)


# ---------------------------------------------------------------------------
# Typed payload schemas (§33) — constrained shapes for each event category.
# Serialised into ``TelemetryEvent.payload`` after secret redaction.
# ---------------------------------------------------------------------------


class ModelCallPayload(BaseModel):
    """MODEL_CALL_* payloads.  Prompt bodies are intentionally NOT duplicated
    here — TraceRecord remains the detailed model I/O record (§11)."""

    provider: Optional[str] = None
    model: Optional[str] = None
    message_count: Optional[int] = None
    finish_reason: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    error_message: Optional[str] = None


class ToolCallPayload(BaseModel):
    """TOOL_CALL_* / TOOL_RETRY payloads.

    ``arguments`` is included **redacted** so operators can see what ran;
    attempt details mirror ToolExecutionResult.attempts without duplication
    of contradictory counts.
    """

    tool_name: str
    arguments: Optional[dict[str, Any]] = None
    attempt: Optional[int] = None
    attempt_count: Optional[int] = None
    retryable: Optional[bool] = None
    output_summary: Optional[str] = None
    error_message: Optional[str] = None
    trigger: Optional[str] = None  # for TOOL_RETRY: why (error code text)


class MemoryPayload(BaseModel):
    """MEMORY_* payloads.  Content is NOT duplicated — the retrieval snapshot
    and write records live in their own M3 tables; telemetry references them
    by metadata (provider, item_count, record id)."""

    memory_provider: Optional[str] = None
    namespace: Optional[str] = None
    item_count: Optional[int] = None
    retrieval_record_id: Optional[str] = None
    write_record_id: Optional[str] = None
    event_role: Optional[str] = None
    error_message: Optional[str] = None


class ApprovalPayload(BaseModel):
    """APPROVAL_*/POLICY_DENIED payloads."""

    approval_id: Optional[str] = None
    tool_name: Optional[str] = None
    reason: Optional[str] = None
    decision_by: Optional[str] = None
    risk_level: Optional[str] = None
    policy_name: Optional[str] = None
    arguments: Optional[dict[str, Any]] = None


class RunLifecyclePayload(BaseModel):
    """RUN_* payloads.  Large final results/errors stay on the Run row;
    telemetry carries summary metadata only."""

    reason: Optional[str] = None
    steps_executed: Optional[int] = None
    status: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    approval_id: Optional[str] = None
