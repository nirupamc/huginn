"""Tool error taxonomy for Huginn.

Every tool execution failure maps to exactly one ``ToolErrorCode``.
This lets the executor and retry policy make decisions based on error
class rather than parsing arbitrary error strings.

Design rules:
- Fewer categories are better — add only when they drive different behavior.
- Each code maps to a default retryability (see ``RETRYABLE_BY_DEFAULT``).
- Tools may override retryability via their ``RetryPolicy``.
"""

from __future__ import annotations

from enum import Enum


class ToolErrorCode(str, Enum):
    """Standardized error codes for tool execution failures."""

    # The arguments supplied by the model do not match the tool's schema.
    # Never retryable — the model must supply correct arguments first.
    INVALID_ARGUMENTS = "INVALID_ARGUMENTS"

    # The requested resource (file, record, etc.) does not exist.
    # Not retryable by default — the resource will not appear by retrying.
    NOT_FOUND = "NOT_FOUND"

    # The operation was refused due to security or permission constraints.
    # Never retryable.
    PERMISSION_DENIED = "PERMISSION_DENIED"

    # The tool exceeded its configured timeout.
    # Optionally retryable depending on policy.
    TIMEOUT = "TIMEOUT"

    # A transient infrastructure or I/O failure that may succeed on retry.
    # Retryable by default.
    TEMPORARY_FAILURE = "TEMPORARY_FAILURE"

    # A deterministic error during execution (e.g. division by zero, bad AST).
    # Not retryable — the same input will produce the same error.
    EXECUTION_ERROR = "EXECUTION_ERROR"

    # The tool name was not found in the registry.
    # Never retryable — the registry is static within a run.
    UNKNOWN_TOOL = "UNKNOWN_TOOL"

    # The action was blocked by the approval policy or a human denial.
    # Never retryable — the decision must be revisited by the human/model.
    APPROVAL_DENIED = "APPROVAL_DENIED"


# Default retryability per error code.
# The executor consults this unless the tool's RetryPolicy overrides it.
RETRYABLE_BY_DEFAULT: dict[ToolErrorCode, bool] = {
    ToolErrorCode.INVALID_ARGUMENTS: False,
    ToolErrorCode.NOT_FOUND: False,
    ToolErrorCode.PERMISSION_DENIED: False,
    ToolErrorCode.TIMEOUT: False,        # conservative default; policy may enable
    ToolErrorCode.TEMPORARY_FAILURE: True,
    ToolErrorCode.EXECUTION_ERROR: False,
    ToolErrorCode.UNKNOWN_TOOL: False,
    ToolErrorCode.APPROVAL_DENIED: False,
}


def is_retryable(code: ToolErrorCode, retryable_codes: set[ToolErrorCode] | None = None) -> bool:
    """Return whether *code* is retryable.

    Args:
        code:            The error code to check.
        retryable_codes: Optional explicit set from the tool's RetryPolicy.
                         If provided, this overrides the default table.

    Returns:
        True if the error should be retried according to policy.
    """
    if retryable_codes is not None:
        return code in retryable_codes
    return RETRYABLE_BY_DEFAULT.get(code, False)
