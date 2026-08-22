"""System prompt construction for the Huginn agent loop.

Keeping prompt logic here rather than inside ``engine.py`` makes it easy
to iterate on wording without touching execution logic.
"""

from __future__ import annotations

import json

from app.models.base import Message, ToolSchema


# ---------------------------------------------------------------------------
# System prompt template
# ---------------------------------------------------------------------------

_SYSTEM_TEMPLATE = """\
You are Huginn, an autonomous agent runtime.

## Your role
You control an agent loop. Each turn you receive the conversation so far and \
must decide on exactly ONE next action.

## Action contract
You MUST respond with a single JSON object — no prose, no markdown fences.

Valid action types:

1. Invoke a tool:
{{
  "type": "tool",
  "tool": "<tool_name>",
  "arguments": {{ ... }}
}}

2. Finish the task when the goal is fully satisfied:
{{
  "type": "finish",
  "result": "<your final answer>"
}}

## Rules
- Output ONLY the JSON object. No other text before or after it.
- You may only call tools that appear in the tool list below.
- Arguments must match the schema shown for each tool.
- Do NOT claim a tool was executed unless Huginn has returned an observation.
- Use observations from previous tool calls before choosing the next action.
- When the goal is fully satisfied, use "finish".
- If you cannot satisfy the goal with the available tools, use "finish" and \
explain why.

## Available tools
{tool_list}
"""


def _render_tool_list(schemas: list[ToolSchema]) -> str:
    """Render tool schemas as a compact, model-readable text block."""
    if not schemas:
        return "(no tools registered)"
    lines: list[str] = []
    for s in schemas:
        param_summary = json.dumps(s.parameters, separators=(",", ":"))
        lines.append(f"- {s.name}: {s.description}\n  parameters: {param_summary}")
    return "\n".join(lines)


def build_system_message(schemas: list[ToolSchema]) -> Message:
    """Construct the system message injected at position 0 of every request.

    Args:
        schemas: Tool schemas from the registry at execution time.

    Returns:
        A ``Message`` with role ``system`` and the rendered prompt.
    """
    tool_list = _render_tool_list(schemas)
    content = _SYSTEM_TEMPLATE.format(tool_list=tool_list)
    return Message(role="system", content=content)


def build_goal_message(goal: str) -> Message:
    """Construct the initial user message describing the task goal.

    Args:
        goal: The natural-language goal string from the Task.

    Returns:
        A ``Message`` with role ``user``.
    """
    return Message(role="user", content=f"Goal: {goal}")


def build_observation_message(
    tool_name: str,
    success: bool,
    output: str | None,
    error: str | None,
) -> Message:
    """Construct a user-role observation message after a tool execution.

    The observation is serialised as JSON so the model receives a consistent,
    machine-readable format rather than arbitrary prose.

    Args:
        tool_name: Name of the tool that was called.
        success:   Whether the tool succeeded.
        output:    Tool output on success (may be None on failure).
        error:     Error message on failure (may be None on success).

    Returns:
        A ``Message`` with role ``user`` containing a JSON observation.
    """
    payload: dict = {
        "tool": tool_name,
        "success": success,
        "output": output,
        "error": error,
    }
    return Message(
        role="user",
        content=f"Observation:\n{json.dumps(payload, indent=2)}",
    )
