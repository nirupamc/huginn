"""Context reconstruction for Run resumption (M2).

When a Run is resumed after a process interruption, the engine must rebuild
the model's conversation history from durable execution data — it must NOT
merely resend the original goal, and it must NOT replay completed tool calls.

The canonical durable source of truth is the persisted ``TraceRecord`` stream
for the Run.  Each trace carries the model output (the action it produced)
and, for tool steps, the tool name / result / error / attempt count needed to
rebuild the exact observation message the model originally received.  We
reconstruct the same ``Message`` list the model would have seen just before
the interruption, then let the resumed loop continue from the next step.
"""

from __future__ import annotations

from typing import Any, Sequence

from app.models.base import Message, ToolSchema
from app.runtime.prompts import (
    build_goal_message,
    build_observation_message,
    build_system_message,
)
from app.tracing.models import TraceRecord


def reconstruct_messages(
    goal: str,
    tool_schemas: list[ToolSchema],
    traces: Sequence[TraceRecord],
) -> list[Message]:
    """Rebuild the conversation history from persisted traces.

    The returned list always begins with the system prompt and the goal
    message, followed by one (assistant action, optional user observation)
    pair per prior step.  The resumed engine appends new steps to this list,
    so the model sees its previous reasoning and tool results before deciding
    the next action.
    """
    messages: list[Message] = [
        build_system_message(tool_schemas),
        build_goal_message(goal),
    ]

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
