"""RunMetrics — aggregate Run observability computed from telemetry (M5).

**Source of truth (§32).**  Metrics are derived from the durable
``TelemetryEvent`` stream only.  Existing persisted entities (Run/Step/
TraceRecord/Memory/Approval tables) remain the detailed records; telemetry
intentionally does not duplicate their payloads, and metrics do not read
them.  This keeps one authoritative aggregation path.

Semantics
---------

* ``duration_ms``            — wall-clock span first→last event on the Run.
* ``step_count``             — highest step number seen on the timeline.
* ``model_call_count``       — logical model calls: MODEL_CALL_COMPLETED +
                               MODEL_CALL_FAILED (one per provider request).
* ``tool_call_count``        — *logical* tool calls (model-issued ToolActions
                               that reached the executor): COMPLETED + FAILED.
                               Retried attempts do NOT inflate this count.
* ``tool_retry_count``       — TOOL_RETRY events (failed non-final attempts).
* ``approval_request_count`` — APPROVAL_REQUESTED events.
* ``memory_retrieval_count`` — MEMORY_RETRIEVAL_COMPLETED + _FAILED.
* ``memory_write_count``     — MEMORY_WRITE_COMPLETED + _FAILED.
* ``error_count``            — every event with ``success is False``
                               (failures, denials, timeouts).
* ``input/output/total_tokens`` — sums over MODEL_CALL_COMPLETED events that
                               reported usage.  **Never estimated.**
* ``token_usage_complete``   — True iff at least one model call completed AND
                               *every* completed call reported usage; False
                               otherwise (partial or missing usage).
* ``model_latency_ms``       — sum of MODEL_CALL_* durations.
* ``tool_latency_ms``        — sum of executor-reported tool durations.
* ``cost``                   — not implemented by design (no vendor pricing).
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from app.telemetry.models import TelemetryEvent, TelemetryEventType


class RunMetrics(BaseModel):
    """Aggregate metrics for one Run."""

    run_id: str
    task_id: str

    duration_ms: float = 0.0
    step_count: int = 0

    model_call_count: int = 0
    tool_call_count: int = 0
    tool_retry_count: int = 0

    approval_request_count: int = 0
    approval_approved_count: int = 0
    approval_denied_count: int = 0

    memory_retrieval_count: int = 0
    memory_write_count: int = 0

    error_count: int = 0

    # Token accounting — None means "unknown", never zero-faked.
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    token_usage_complete: bool = False

    model_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0

    cost: Optional[float] = Field(
        default=None,
        description="Not implemented in M5 — no vendor pricing is hardcoded.",
    )


def compute_run_metrics(events: list[TelemetryEvent]) -> RunMetrics:
    """Compute :class:`RunMetrics` from a Run's ordered telemetry events."""
    if not events:
        raise ValueError("cannot compute metrics for an empty event list")

    ordered = sorted(events, key=lambda e: e.sequence or 0)
    first, last = ordered[0], ordered[-1]
    run_id = first.run_id
    task_id = first.task_id

    def _count(*types: TelemetryEventType) -> int:
        wanted = {t.value for t in types}
        return sum(1 for e in ordered if e.event_type.value in wanted)

    duration_ms = 0.0
    if len(ordered) >= 2:
        start = _as_datetime(first.timestamp)
        end = _as_datetime(last.timestamp)
        duration_ms = max(0.0, (end - start).total_seconds() * 1000.0)

    step_count = max((e.step_number or 0) for e in ordered)

    # --- token usage -------------------------------------------------------
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    completed_model_calls = 0
    calls_with_usage = 0

    for e in ordered:
        if e.event_type is not TelemetryEventType.MODEL_CALL_COMPLETED:
            continue
        completed_model_calls += 1
        usage_present = (
            e.payload.get("prompt_tokens") is not None
            and e.payload.get("completion_tokens") is not None
            and e.payload.get("total_tokens") is not None
        )
        if not usage_present:
            continue
        calls_with_usage += 1
        input_tokens = (input_tokens or 0) + int(e.payload["prompt_tokens"])
        output_tokens = (output_tokens or 0) + int(e.payload["completion_tokens"])
        total_tokens = (total_tokens or 0) + int(e.payload["total_tokens"])

    token_usage_complete = (
        completed_model_calls > 0 and calls_with_usage == completed_model_calls
    )
    if not token_usage_complete:
        # Partial usage must never look complete: drop the partial sums.
        input_tokens = output_tokens = total_tokens = None

    # --- latencies ----------------------------------------------------------
    model_latency_ms = sum(
        e.duration_ms
        for e in ordered
        if e.event_type.value.startswith("MODEL_CALL") and e.duration_ms is not None
    )
    tool_latency_ms = sum(
        e.duration_ms
        for e in ordered
        if e.event_type.value.startswith("TOOL_CALL")
        and e.event_type is not TelemetryEventType.TOOL_RETRY
        and e.duration_ms is not None
    )

    return RunMetrics(
        run_id=run_id,
        task_id=task_id,
        duration_ms=round(duration_ms, 3),
        step_count=step_count,
        model_call_count=_count(
            TelemetryEventType.MODEL_CALL_COMPLETED,
            TelemetryEventType.MODEL_CALL_FAILED,
        ),
        tool_call_count=_count(
            TelemetryEventType.TOOL_CALL_COMPLETED,
            TelemetryEventType.TOOL_CALL_FAILED,
        ),
        tool_retry_count=_count(TelemetryEventType.TOOL_RETRY),
        approval_request_count=_count(TelemetryEventType.APPROVAL_REQUESTED),
        approval_approved_count=_count(TelemetryEventType.APPROVAL_APPROVED),
        approval_denied_count=_count(TelemetryEventType.APPROVAL_DENIED),
        memory_retrieval_count=_count(
            TelemetryEventType.MEMORY_RETRIEVAL_COMPLETED,
            TelemetryEventType.MEMORY_RETRIEVAL_FAILED,
        ),
        memory_write_count=_count(
            TelemetryEventType.MEMORY_WRITE_COMPLETED,
            TelemetryEventType.MEMORY_WRITE_FAILED,
        ),
        error_count=sum(1 for e in ordered if e.success is False),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        token_usage_complete=token_usage_complete,
        model_latency_ms=round(model_latency_ms, 3),
        tool_latency_ms=round(tool_latency_ms, 3),
    )


def _as_datetime(value) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))
