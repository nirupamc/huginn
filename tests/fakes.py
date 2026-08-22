"""Test fakes for Huginn M0B tests.

Contains deterministic stand-ins for external dependencies so the full
agent loop can be exercised without a real LLM server.

Exports:
    MockModelProvider       — returns a pre-programmed sequence of responses
    SlowTool                — a BaseTool that sleeps before returning
    make_tool_response      — helper to build a JSON tool-action content string
    make_finish_response    — helper to build a JSON finish-action content string
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from typing import Any

from app.models.base import Message, ModelResponse, ToolSchema
from app.models.openai_compatible import ProviderError
from app.tools.base import BaseTool, ToolResult


# ---------------------------------------------------------------------------
# Response-string helpers
# ---------------------------------------------------------------------------


def make_tool_response(tool_name: str, arguments: dict[str, Any] | None = None) -> str:
    """Return a JSON string that the engine will parse as a ToolAction."""
    return json.dumps(
        {"type": "tool", "tool": tool_name, "arguments": arguments or {}},
        separators=(",", ":"),
    )


def make_finish_response(result: str) -> str:
    """Return a JSON string that the engine will parse as a FinishAction."""
    return json.dumps({"type": "finish", "result": result}, separators=(",", ":"))


# ---------------------------------------------------------------------------
# MockModelProvider
# ---------------------------------------------------------------------------


class MockModelProvider:
    """Deterministic model provider for tests.

    Accepts a sequence of response strings (or exceptions) and yields them
    in order.  When the sequence is exhausted any further call raises
    ``StopIteration``, which will surface as a test failure.

    Supported queue items:
        str                    — returned as ``ModelResponse.content``
        ProviderError          — raised directly
        asyncio.TimeoutError   — raised directly (simulates a hung provider)
        Exception subclass     — raised directly

    Usage::

        provider = MockModelProvider([
            make_tool_response("list_files"),
            make_finish_response("done"),
        ])
    """

    def __init__(self, responses: list[str | Exception]) -> None:
        self._queue: deque[str | Exception] = deque(responses)
        # Track every call for assertion in tests
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
    ) -> ModelResponse:
        """Return the next queued response or raise the next queued exception."""
        self.calls.append(
            {
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "tools": [t.name for t in tools],
            }
        )

        if not self._queue:
            raise RuntimeError(
                "MockModelProvider queue is empty — more calls were made than expected"
            )

        item = self._queue.popleft()

        if isinstance(item, BaseException):
            raise item
        if isinstance(item, type) and issubclass(item, BaseException):
            raise item()

        return ModelResponse(content=item, model="mock-model")

    @property
    def calls_remaining(self) -> int:
        return len(self._queue)


# ---------------------------------------------------------------------------
# SlowTool
# ---------------------------------------------------------------------------


class SlowTool(BaseTool):
    """A tool that sleeps for a configurable duration before returning.

    Used to test tool-timeout handling in the engine.
    """

    def __init__(self, sleep_seconds: float) -> None:
        self._sleep = sleep_seconds

    @property
    def name(self) -> str:
        return "slow_tool"

    @property
    def description(self) -> str:
        return f"A deliberately slow tool that sleeps for {self._sleep}s."

    @property
    def schema(self) -> ToolSchema:
        from app.models.base import ToolSchema as TS
        return TS(
            name=self.name,
            description=self.description,
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        await asyncio.sleep(self._sleep)
        return ToolResult.ok(output="slow_tool done")
