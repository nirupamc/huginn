"""Custom runtime exceptions for the Huginn agent loop.

These exceptions are raised by the engine and its collaborators.
They are intentionally distinct so that callers can catch specific
failure modes rather than catching broad ``Exception``.

Hierarchy:
    AgentRuntimeError           — base for all runtime failures
    ├── ActionParsingError       — model output could not be parsed into an Action
    ├── MaxStepsExceededError    — run hit RuntimeLimits.max_steps without FINISH
    ├── ModelExecutionError      — model provider raised or returned an error
    └──     ToolExecutionTimeoutError — tool took longer than RuntimeLimits.tool_timeout_seconds
    ResumeNotAllowedError    — a Run cannot be resumed in its current state
"""

from __future__ import annotations


class AgentRuntimeError(Exception):
    """Base class for all Huginn agent runtime errors.

    All errors that cause a Run to enter FAILED status are subclasses of
    this exception.  The API layer catches ``AgentRuntimeError`` and maps
    it to a clean HTTP response.
    """


class ActionParsingError(AgentRuntimeError):
    """The model returned output that could not be parsed into a valid Action.

    This typically means the model produced non-JSON text, used an unknown
    action type, or omitted required fields.
    """

    def __init__(self, message: str, raw_output: str | None = None) -> None:
        super().__init__(message)
        self.raw_output = raw_output


class MaxStepsExceededError(AgentRuntimeError):
    """The run reached ``RuntimeLimits.max_steps`` without a FINISH action."""

    def __init__(self, max_steps: int) -> None:
        super().__init__(
            f"Maximum step limit reached ({max_steps} steps) without a FINISH action"
        )
        self.max_steps = max_steps


class ModelExecutionError(AgentRuntimeError):
    """The model provider raised an error or returned an unusable response.

    Wraps ``ProviderError`` and asyncio ``TimeoutError`` from the model call.
    """

    def __init__(self, message: str, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.__cause__ = cause


class ToolExecutionTimeoutError(AgentRuntimeError):
    """A tool took longer than ``RuntimeLimits.tool_timeout_seconds``."""

    def __init__(self, tool_name: str, timeout_seconds: int) -> None:
        super().__init__(
            f"Tool '{tool_name}' timed out after {timeout_seconds}s"
        )
        self.tool_name = tool_name
        self.timeout_seconds = timeout_seconds


class ResumeNotAllowedError(AgentRuntimeError):
    """Raised when :meth:`AgentEngine.resume` is called on a non-resumable Run.

    A Run is resumable only while it is RUNNING (or PENDING).  COMPLETED and
    FAILED runs must not be silently resumed — doing so would corrupt their
    already-terminal state.
    """

    def __init__(self, run_id: str, reason: str) -> None:
        super().__init__(f"Cannot resume run {run_id}: {reason}")
        self.run_id = run_id
        self.reason = reason
