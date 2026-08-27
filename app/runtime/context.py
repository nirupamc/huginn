"""Context reconstruction for Run resumption (M2/M3).

When a Run is resumed after a process interruption the engine rebuilds the
model's conversation history from durable execution data — it must NOT merely
resend the goal and must NOT replay completed tool calls.

Canonical durable source of truth: the persisted ``TraceRecord`` stream for
the Run.  The persisted memory-retrieval snapshot (M3) is also injected so the
resumed run sees the *same* memory context it originally retrieved, without a
second query to the memory provider (resume does not re-query memory).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from app.models.base import Message, ToolSchema
from app.runtime.prompts import (
    build_goal_message,
    build_memory_context_message,
    build_observation_message,
    build_system_message,
)
from app.tracing.models import TraceRecord


def reconstruct_messages(
    goal: str,
    tool_schemas: list[ToolSchema],
    traces: Sequence[TraceRecord],
    memory_items: Optional[list] = None,
    memory_context_text: Optional[str] = None,
) -> list[Message]:
    """Rebuild the conversation history.

    Ordering (M3):

        SYSTEM  — runtime instructions
        SYSTEM  — long-term memory context (only when items exist)
        USER    — goal
        ...prior (assistant action, observation) pairs...

    ``memory_items``/``memory_context_text`` come from a *persisted* retrieval
    snapshot on resume, or from a freshly-performed retrieval on a new run.
    """
    messages: list[Message] = [build_system_message(tool_schemas)]

    memory_msg = build_memory_context_message(memory_items or [], context_text=memory_context_text)
    if memory_msg is not None:
        messages.append(memory_msg)

    messages.append(build_goal_message(goal))

    for trace in sorted(traces, key=lambda t: t.step_number):
        if trace.model_output:
            messages.append(Message(role="assistant", content=trace.model_output))

        if trace.tool_name:
            success = (
                trace.tool_success
                if trace.tool_success is not None
                else trace.tool_error is None
            )
            messages.append(build_observation_message(
                tool_name=trace.tool_name,
                success=success,
                output=trace.tool_result,
                error=trace.tool_error,
                error_code=trace.tool_error_code,
                attempt_count=trace.tool_attempt_count or 1,
            ))

    return messages
