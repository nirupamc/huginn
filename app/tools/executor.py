"""ToolExecutor — centralized tool execution policy layer.

Responsibilities:
    1. Resolve the tool from the registry (UNKNOWN_TOOL on miss).
    2. Validate arguments against the tool's ``args_model`` (INVALID_ARGUMENTS).
    3. Execute the tool under a per-tool or global timeout (TIMEOUT).
    4. Catch unexpected exceptions (EXECUTION_ERROR).
    5. Classify ``ToolResult`` failures using ``error_code`` metadata.
    6. Apply the tool's ``RetryPolicy``:
       - Only retry error codes marked retryable.
       - Wait between attempts using the policy's backoff.
       - Never retry INVALID_ARGUMENTS or UNKNOWN_TOOL.
    7. Return a single ``ToolExecutionResult`` — no raw exceptions escape.

The AgentEngine calls::

    result = await executor.execute(tool_name, arguments)

and never deals with timeouts, validation, or retry logic itself.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from pydantic import ValidationError

from app.tools.base import BaseTool, ToolResult
from app.tools.errors import RETRYABLE_BY_DEFAULT, ToolErrorCode, is_retryable
from app.tools.registry import ToolNotFoundError, ToolRegistry
from app.tools.result import ToolAttemptRecord, ToolExecutionResult
from app.tools.retry import NO_RETRY, RetryPolicy

logger = logging.getLogger("huginn.tools")

# Default injectable sleep — replaced in tests to avoid real delays.
_DEFAULT_SLEEP: Callable[[float], Awaitable[None]] = asyncio.sleep


class ToolExecutor:
    """Executes tools with validation, timeout, error classification, and retry.

    Args:
        registry:              The tool registry to resolve tool names against.
        default_timeout_seconds: Fallback timeout when a tool has no per-tool override.
        sleep_fn:              Async sleep callable; injectable for tests.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        default_timeout_seconds: float = 30.0,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._registry = registry
        self._default_timeout = default_timeout_seconds
        self._sleep = sleep_fn or _DEFAULT_SLEEP

    # ---------------------------------------------------------------- public

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolExecutionResult:
        """Execute a tool by name with the given arguments.

        This method never raises — all outcomes are captured in the result.

        Args:
            tool_name:  Name of the tool to invoke.
            arguments:  Raw arguments dict from the model action.

        Returns:
            A fully populated ``ToolExecutionResult``.
        """
        # ------------------------------------------------ 1. Resolve tool
        try:
            tool = self._registry.get(tool_name)
        except ToolNotFoundError:
            available = [t.name for t in self._registry.list()]
            error_msg = (
                f"Unknown tool: '{tool_name}'. "
                f"Available tools: {available}"
            )
            logger.warning("Unknown tool requested: %r", tool_name)
            return ToolExecutionResult.fail(
                tool_name=tool_name,
                error=error_msg,
                error_code=ToolErrorCode.UNKNOWN_TOOL,
                retryable=False,
            )

        # ----------------------------------------- 2. Validate arguments
        validated_args, validation_error = self._validate_arguments(tool, arguments)
        if validation_error is not None:
            logger.debug("Argument validation failed for %r: %s", tool_name, validation_error)
            return ToolExecutionResult.fail(
                tool_name=tool_name,
                error=validation_error,
                error_code=ToolErrorCode.INVALID_ARGUMENTS,
                retryable=False,
                validated_arguments=arguments,
            )

        # ----------------------------------------- 3. Execute with retry
        policy: RetryPolicy = tool.retry_policy
        timeout = self._default_timeout
        attempts: list[ToolAttemptRecord] = []
        total_start = time.monotonic()

        for attempt_number in range(1, policy.max_attempts + 1):
            attempt_start = time.monotonic()
            attempt_started_at = datetime.now(tz=timezone.utc)

            logger.debug(
                "Executing tool %r  attempt=%d/%d",
                tool_name, attempt_number, policy.max_attempts,
            )

            # ------------------------------------ execute under timeout
            tool_result, error_code = await self._run_with_timeout(
                tool, validated_args, timeout
            )
            attempt_latency = (time.monotonic() - attempt_start) * 1000.0

            attempt_rec = ToolAttemptRecord(
                attempt_number=attempt_number,
                started_at=attempt_started_at,
                finished_at=datetime.now(tz=timezone.utc),
                latency_ms=attempt_latency,
                success=tool_result.success if tool_result else False,
                error_code=error_code,
                error=tool_result.error if tool_result and not tool_result.success else None,
            )
            attempts.append(attempt_rec)

            if tool_result is not None and tool_result.success:
                total_latency = (time.monotonic() - total_start) * 1000.0
                return ToolExecutionResult.ok(
                    tool_name=tool_name,
                    output=tool_result.output or "",
                    validated_arguments=validated_args,
                    attempts=attempts,
                    total_latency_ms=total_latency,
                )

            # ------------------------------------ failure classification
            final_error_code = error_code or ToolErrorCode.EXECUTION_ERROR
            final_error = (
                (tool_result.error if tool_result else None)
                or f"Tool execution failed with code {final_error_code}"
            )

            # --------------------------------- retry decision
            if policy.should_retry(final_error_code, attempt_number):
                delay = policy.delay_for(attempt_number)
                logger.debug(
                    "Retrying tool %r after %.2fs  error_code=%s",
                    tool_name, delay, final_error_code,
                )
                if delay > 0:
                    await self._sleep(delay)
                continue

            # --------------------------------- no more retries
            break

        total_latency = (time.monotonic() - total_start) * 1000.0
        final_error_code = attempts[-1].error_code or ToolErrorCode.EXECUTION_ERROR
        final_error = attempts[-1].error or f"Tool failed: {final_error_code}"
        final_retryable = is_retryable(final_error_code, policy.retryable_codes)

        return ToolExecutionResult.fail(
            tool_name=tool_name,
            error=final_error,
            error_code=final_error_code,
            retryable=final_retryable,
            validated_arguments=validated_args,
            attempts=attempts,
            total_latency_ms=total_latency,
        )

    # --------------------------------------------------------------- private

    def _validate_arguments(
        self,
        tool: BaseTool,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None]:
        """Validate *arguments* against the tool's ``args_model``.

        Returns:
            (validated_dict, None)           on success
            (raw_arguments, error_message)   on failure
        """
        model_cls = tool.args_model
        if model_cls is None:
            # No model declared — pass arguments through as-is.
            return arguments, None
        try:
            validated = model_cls.model_validate(arguments)
            return validated.model_dump(), None
        except ValidationError as exc:
            # Build a concise, model-readable error message.
            errors = exc.errors(include_url=False)
            msgs = []
            for e in errors:
                loc = ".".join(str(l) for l in e["loc"]) if e["loc"] else "?"
                msgs.append(f"{loc}: {e['msg']}")
            return arguments, f"Invalid arguments for '{tool.name}': {'; '.join(msgs)}"

    async def _run_with_timeout(
        self,
        tool: BaseTool,
        arguments: dict[str, Any],
        timeout: float,
    ) -> tuple[ToolResult | None, ToolErrorCode | None]:
        """Execute the tool under a timeout.

        Returns:
            (ToolResult, None)             on normal completion (success or fail)
            (None, ToolErrorCode.TIMEOUT)  on timeout
            (ToolResult.fail(...), ToolErrorCode.EXECUTION_ERROR)  on unexpected exception
        """
        try:
            tool_result = await asyncio.wait_for(
                tool.execute(arguments),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("Tool %r timed out after %.1fs", tool.name, timeout)
            timeout_result = ToolResult.fail(
                f"Tool '{tool.name}' timed out after {timeout:.0f}s",
                metadata={"error_code": ToolErrorCode.TIMEOUT},
            )
            return timeout_result, ToolErrorCode.TIMEOUT
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected exception from tool %r", tool.name)
            crash_result = ToolResult.fail(
                f"Tool '{tool.name}' raised an unexpected error: {type(exc).__name__}",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR},
            )
            return crash_result, ToolErrorCode.EXECUTION_ERROR

        # Extract error_code from metadata if the tool set it.
        if not tool_result.success:
            ec = tool_result.metadata.get("error_code")
            if isinstance(ec, ToolErrorCode):
                return tool_result, ec
            # Tool returned failure without a code — classify as EXECUTION_ERROR.
            return tool_result, ToolErrorCode.EXECUTION_ERROR

        return tool_result, None
