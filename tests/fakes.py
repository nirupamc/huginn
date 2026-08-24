"""Test fakes for Huginn tests.

M1 additions:
    FlakyTool            — first attempt TEMPORARY_FAILURE, then success
    AlwaysFailingTool    — always TEMPORARY_FAILURE
    CrashingTool         — raises RuntimeError on execute()
    SlowTool             — sleeps longer than any reasonable timeout (unchanged)

All M0B fakes preserved:
    MockModelProvider
    make_tool_response / make_finish_response
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from typing import Any

from app.models.base import Message, ModelResponse, ToolSchema
from app.models.openai_compatible import ProviderError
from app.tools.base import BaseTool, ToolResult
from app.tools.errors import ToolErrorCode


# ---------------------------------------------------------------------------
# Response-string helpers
# ---------------------------------------------------------------------------


def make_tool_response(tool_name: str, arguments: dict[str, Any] | None = None) -> str:
    return json.dumps(
        {"type": "tool", "tool": tool_name, "arguments": arguments or {}},
        separators=(",", ":"),
    )


def make_finish_response(result: str) -> str:
    return json.dumps({"type": "finish", "result": result}, separators=(",", ":"))


# ---------------------------------------------------------------------------
# MockModelProvider
# ---------------------------------------------------------------------------


class MockModelProvider:
    """Deterministic model provider — returns queued responses in order."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._queue: deque[str | Exception] = deque(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate(self, messages: list[Message], tools: list[ToolSchema]) -> ModelResponse:
        self.calls.append(
            {
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "tools": [t.name for t in tools],
            }
        )
        if not self._queue:
            raise RuntimeError("MockModelProvider queue is empty")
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
# SlowTool  (M0B — unchanged)
# ---------------------------------------------------------------------------


class SlowTool(BaseTool):
    """Sleeps longer than any reasonable timeout. Used for timeout tests."""

    def __init__(self, sleep_seconds: float = 60.0) -> None:
        self._sleep = sleep_seconds

    @property
    def name(self) -> str:
        return "slow_tool"

    @property
    def description(self) -> str:
        return f"Sleeps for {self._sleep}s."

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        await asyncio.sleep(self._sleep)
        return ToolResult.ok(output="slow_tool done")


# ---------------------------------------------------------------------------
# FlakyTool  (M1)
# ---------------------------------------------------------------------------


class FlakyTool(BaseTool):
    """Fails on the first N attempts, then succeeds.

    Useful for testing retry success.

    Args:
        fail_times: Number of initial attempts that return TEMPORARY_FAILURE.
                    Default is 1 (fail once, succeed on attempt 2).
    """

    def __init__(self, fail_times: int = 1) -> None:
        self._fail_times = fail_times
        self._call_count = 0

    @property
    def name(self) -> str:
        return "flaky_tool"

    @property
    def description(self) -> str:
        return "Fails the first few times, then succeeds."

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self._call_count += 1
        if self._call_count <= self._fail_times:
            return ToolResult.fail(
                f"Transient failure on attempt {self._call_count}",
                metadata={"error_code": ToolErrorCode.TEMPORARY_FAILURE},
            )
        return ToolResult.ok(output=f"flaky_tool succeeded on attempt {self._call_count}")

    @property
    def call_count(self) -> int:
        return self._call_count


# ---------------------------------------------------------------------------
# AlwaysFailingTool  (M1)
# ---------------------------------------------------------------------------


class AlwaysFailingTool(BaseTool):
    """Always returns TEMPORARY_FAILURE. Used for retry-exhaustion tests."""

    @property
    def name(self) -> str:
        return "always_failing_tool"

    @property
    def description(self) -> str:
        return "Always fails with TEMPORARY_FAILURE."

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult.fail(
            "Permanent transient failure",
            metadata={"error_code": ToolErrorCode.TEMPORARY_FAILURE},
        )


# ---------------------------------------------------------------------------
# CrashingTool  (M1)
# ---------------------------------------------------------------------------


class CrashingTool(BaseTool):
    """Raises RuntimeError unconditionally. Tests unexpected-exception handling."""

    @property
    def name(self) -> str:
        return "crashing_tool"

    @property
    def description(self) -> str:
        return "Always raises RuntimeError."

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        raise RuntimeError("boom — unexpected tool crash")
