"""Comprehensive unit tests for ToolExecutor.

No live model or real filesystem required for most tests.
Uses fakes and tmp_path fixtures.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from app.tools.base import BaseTool, ToolResult
from app.tools.errors import ToolErrorCode
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tools.result import ToolExecutionResult
from app.tools.retry import RetryPolicy
from tests.fakes import AlwaysFailingTool, CrashingTool, FlakyTool, SlowTool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _registry(*tools: BaseTool) -> ToolRegistry:
    r = ToolRegistry()
    for t in tools:
        r.register(t)
    return r


def _executor(
    registry: ToolRegistry,
    timeout: float = 10.0,
    sleep_fn=None,
) -> ToolExecutor:
    return ToolExecutor(
        registry=registry,
        default_timeout_seconds=timeout,
        sleep_fn=sleep_fn or (lambda _: asyncio.sleep(0)),
    )


# ---------------------------------------------------------------------------
# Minimal stub tools
# ---------------------------------------------------------------------------


class EchoTool(BaseTool):
    """Returns the 'message' argument as output."""

    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "Echo a message."

    @property
    def schema(self):
        from app.models.base import ToolSchema
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult.ok(output=arguments.get("message", ""))


class ValidatedEchoTool(BaseTool):
    """Echo tool with a typed args_model."""

    @property
    def name(self) -> str:
        return "validated_echo"

    @property
    def description(self) -> str:
        return "Echo with validation."

    @property
    def args_model(self):
        from pydantic import BaseModel, Field

        class EchoArgs(BaseModel):
            message: str = Field(..., min_length=1)

        return EchoArgs

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult.ok(output=arguments["message"])


# ---------------------------------------------------------------------------
# 1. Successful execution
# ---------------------------------------------------------------------------


async def test_successful_execution_returns_ok_result() -> None:
    ex = _executor(_registry(EchoTool()))
    result = await ex.execute("echo", {"message": "hello"})
    assert result.success
    assert result.output == "hello"
    assert result.tool_name == "echo"
    assert result.error is None
    assert result.error_code is None


async def test_successful_execution_records_one_attempt() -> None:
    ex = _executor(_registry(EchoTool()))
    result = await ex.execute("echo", {"message": "hi"})
    assert result.attempt_count == 1
    assert len(result.attempts) == 1
    assert result.attempts[0].success is True


async def test_successful_execution_records_latency() -> None:
    ex = _executor(_registry(EchoTool()))
    result = await ex.execute("echo", {"message": "x"})
    assert result.total_latency_ms is not None
    assert result.total_latency_ms >= 0.0


async def test_validated_args_passed_to_execute() -> None:
    ex = _executor(_registry(ValidatedEchoTool()))
    result = await ex.execute("validated_echo", {"message": "world"})
    assert result.success
    assert result.output == "world"


# ---------------------------------------------------------------------------
# 2. Argument validation failure
# ---------------------------------------------------------------------------


async def test_invalid_args_returns_invalid_arguments_code() -> None:
    ex = _executor(_registry(ValidatedEchoTool()))
    result = await ex.execute("validated_echo", {"wrong_field": "oops"})
    assert not result.success
    assert result.error_code == ToolErrorCode.INVALID_ARGUMENTS


async def test_invalid_args_does_not_call_execute() -> None:
    """Tool.execute() must NOT be called when validation fails."""

    class SpyTool(ValidatedEchoTool):
        executed = False

        async def execute(self, arguments):
            SpyTool.executed = True
            return await super().execute(arguments)

    SpyTool.executed = False
    ex = _executor(_registry(SpyTool()))
    result = await ex.execute("validated_echo", {})
    assert not result.success
    assert result.error_code == ToolErrorCode.INVALID_ARGUMENTS
    assert SpyTool.executed is False


async def test_invalid_args_not_retried() -> None:
    flaky = FlakyTool(fail_times=99)  # would succeed if retried
    ex = _executor(_registry(flaky))
    # FlakyTool has no args_model, so pass invalid data a different way:
    # Instead, use ValidatedEchoTool which has strict validation.
    validated = ValidatedEchoTool()
    ex2 = _executor(_registry(validated))
    result = await ex2.execute("validated_echo", {"not_message": 123})
    assert not result.success
    assert result.error_code == ToolErrorCode.INVALID_ARGUMENTS
    assert result.attempt_count == 1  # no retry


# ---------------------------------------------------------------------------
# 3. Unknown tool
# ---------------------------------------------------------------------------


async def test_unknown_tool_returns_unknown_tool_code() -> None:
    ex = _executor(_registry())
    result = await ex.execute("nonexistent_tool", {})
    assert not result.success
    assert result.error_code == ToolErrorCode.UNKNOWN_TOOL


async def test_unknown_tool_includes_available_tools_in_error() -> None:
    ex = _executor(_registry(EchoTool()))
    result = await ex.execute("missing", {})
    assert result.error is not None
    assert "echo" in result.error.lower() or "available" in result.error.lower()


async def test_unknown_tool_not_retried() -> None:
    ex = _executor(_registry())
    result = await ex.execute("ghost", {})
    assert result.attempt_count == 1


# ---------------------------------------------------------------------------
# 4. Temporary failure with retry → success
# ---------------------------------------------------------------------------


async def test_retry_success_on_second_attempt() -> None:
    flaky = FlakyTool(fail_times=1)
    policy = RetryPolicy(
        max_attempts=3,
        initial_delay_seconds=0.0,
        retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
    )

    class FlakyWithPolicy(FlakyTool):
        @property
        def retry_policy(self) -> RetryPolicy:
            return policy

    tool = FlakyWithPolicy(fail_times=1)
    ex = _executor(_registry(tool))
    result = await ex.execute("flaky_tool", {})
    assert result.success
    assert result.attempt_count == 2
    assert tool.call_count == 2


async def test_retry_attempt_records_are_correct() -> None:
    class FlakyWithPolicy(FlakyTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.0,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    tool = FlakyWithPolicy(fail_times=1)
    ex = _executor(_registry(tool))
    result = await ex.execute("flaky_tool", {})
    assert len(result.attempts) == 2
    assert result.attempts[0].success is False
    assert result.attempts[0].error_code == ToolErrorCode.TEMPORARY_FAILURE
    assert result.attempts[1].success is True


# ---------------------------------------------------------------------------
# 5. Retry exhaustion
# ---------------------------------------------------------------------------


async def test_retry_exhaustion_stops_at_max_attempts() -> None:
    class FailingWithPolicy(AlwaysFailingTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.0,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    tool = FailingWithPolicy()
    ex = _executor(_registry(tool))
    result = await ex.execute("always_failing_tool", {})
    assert not result.success
    assert result.attempt_count == 3
    assert len(result.attempts) == 3


async def test_retry_exhaustion_returns_last_error_code() -> None:
    class FailingWithPolicy(AlwaysFailingTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.0,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    tool = FailingWithPolicy()
    ex = _executor(_registry(tool))
    result = await ex.execute("always_failing_tool", {})
    assert result.error_code == ToolErrorCode.TEMPORARY_FAILURE


# ---------------------------------------------------------------------------
# 6. Non-retryable errors do not retry
# ---------------------------------------------------------------------------


async def test_execution_error_not_retried_by_default() -> None:
    class ExecutionErrorTool(BaseTool):
        call_count = 0

        @property
        def name(self):
            return "exec_error_tool"

        @property
        def description(self):
            return "always EXECUTION_ERROR"

        @property
        def schema(self):
            from app.models.base import ToolSchema
            return ToolSchema(name=self.name, description=self.description,
                              parameters={"type": "object", "properties": {}, "required": []})

        @property
        def retry_policy(self):
            return RetryPolicy(max_attempts=3, initial_delay_seconds=0.0)

        async def execute(self, arguments):
            ExecutionErrorTool.call_count += 1
            return ToolResult.fail(
                "hard error",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR},
            )

    ExecutionErrorTool.call_count = 0
    tool = ExecutionErrorTool()
    ex = _executor(_registry(tool))
    result = await ex.execute("exec_error_tool", {})
    assert not result.success
    assert result.attempt_count == 1  # no retry for EXECUTION_ERROR


# ---------------------------------------------------------------------------
# 7. Timeout
# ---------------------------------------------------------------------------


async def test_timeout_returns_timeout_error_code() -> None:
    slow = SlowTool(sleep_seconds=60)
    ex = _executor(_registry(slow), timeout=0.05)
    result = await ex.execute("slow_tool", {})
    assert not result.success
    assert result.error_code == ToolErrorCode.TIMEOUT


async def test_timeout_attempt_count_is_one_by_default() -> None:
    slow = SlowTool(sleep_seconds=60)
    ex = _executor(_registry(slow), timeout=0.05)
    result = await ex.execute("slow_tool", {})
    assert result.attempt_count == 1  # not retried by default


# ---------------------------------------------------------------------------
# 8. Unexpected exception
# ---------------------------------------------------------------------------


async def test_unexpected_exception_returns_execution_error() -> None:
    ex = _executor(_registry(CrashingTool()))
    result = await ex.execute("crashing_tool", {})
    assert not result.success
    assert result.error_code == ToolErrorCode.EXECUTION_ERROR


async def test_unexpected_exception_does_not_expose_stack_trace() -> None:
    ex = _executor(_registry(CrashingTool()))
    result = await ex.execute("crashing_tool", {})
    # Error message should mention the exception type but not a full traceback
    assert result.error is not None
    assert "Traceback" not in result.error
    assert "crashing_tool" in result.error


async def test_unexpected_exception_does_not_crash_runtime() -> None:
    """The executor must not propagate the RuntimeError."""
    ex = _executor(_registry(CrashingTool()))
    # Should not raise
    result = await ex.execute("crashing_tool", {})
    assert isinstance(result, ToolExecutionResult)


# ---------------------------------------------------------------------------
# 9. Backoff behavior
# ---------------------------------------------------------------------------


async def test_backoff_delays_are_called_between_attempts() -> None:
    """Verify the sleep function is called with the expected delays."""
    delays_recorded: list[float] = []

    async def record_sleep(seconds: float) -> None:
        delays_recorded.append(seconds)

    class FailingWithPolicy(AlwaysFailingTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.1,
                backoff_multiplier=2.0,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    tool = FailingWithPolicy()
    ex = ToolExecutor(
        registry=_registry(tool),
        default_timeout_seconds=10.0,
        sleep_fn=record_sleep,
    )
    result = await ex.execute("always_failing_tool", {})
    assert not result.success
    assert result.attempt_count == 3
    # Sleep called between attempt 1→2 and 2→3; NOT after the final attempt.
    assert len(delays_recorded) == 2
    assert delays_recorded[0] == pytest.approx(0.1)
    assert delays_recorded[1] == pytest.approx(0.2)


async def test_no_sleep_after_final_attempt() -> None:
    delays: list[float] = []

    async def record_sleep(s):
        delays.append(s)

    class FailOnce(FlakyTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.5,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    tool = FailOnce(fail_times=1)
    ex = ToolExecutor(
        registry=_registry(tool),
        default_timeout_seconds=10.0,
        sleep_fn=record_sleep,
    )
    result = await ex.execute("flaky_tool", {})
    # Succeeds on attempt 2, so there should be exactly 1 sleep (before attempt 2).
    assert result.success
    assert len(delays) == 1


# ---------------------------------------------------------------------------
# 10. Schema generation from args_model
# ---------------------------------------------------------------------------


async def test_schema_generated_from_args_model() -> None:
    from app.tools.builtin.calculator import CalculatorTool
    tool = CalculatorTool()
    schema = tool.schema
    assert schema.name == "calculator"
    assert "expression" in schema.parameters.get("properties", {})
    assert "expression" in schema.parameters.get("required", [])


async def test_read_file_schema_generated_from_args_model() -> None:
    from app.tools.builtin.read_file import ReadFileTool
    tool = ReadFileTool()
    schema = tool.schema
    assert "path" in schema.parameters.get("properties", {})


async def test_list_files_schema_has_optional_fields() -> None:
    from app.tools.builtin.list_files import ListFilesTool
    tool = ListFilesTool()
    schema = tool.schema
    assert "path" in schema.parameters.get("properties", {})
    assert "recursive" in schema.parameters.get("properties", {})
