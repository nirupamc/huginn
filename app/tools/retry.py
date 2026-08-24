"""Retry policy model and backoff calculation for tool execution.

Design goals:
- Deterministic: no random jitter so tests remain fast and predictable.
- Bounded: ``max_delay_seconds`` caps the wait between attempts.
- Conservative defaults: ``max_attempts=1`` means no retries unless configured.
- Injected sleep: the executor passes in a sleep callable so tests can
  override it without patching ``asyncio.sleep`` globally.
"""

from __future__ import annotations

import asyncio
from typing import Callable, Coroutine

from pydantic import BaseModel, Field

from app.tools.errors import ToolErrorCode, RETRYABLE_BY_DEFAULT, is_retryable


class RetryPolicy(BaseModel):
    """Configures retry behavior for a single tool.

    Attributes:
        max_attempts:         Total number of execution attempts (1 = no retry).
        initial_delay_seconds: Delay before the second attempt.
        backoff_multiplier:   Multiplicative factor applied after each failure.
        max_delay_seconds:    Upper bound on the inter-attempt delay.
        retryable_codes:      Error codes that trigger a retry.  If ``None``,
                              ``RETRYABLE_BY_DEFAULT`` is used.
    """

    max_attempts: int = Field(
        default=1,
        ge=1,
        description="Total attempts including the first; 1 means no retry",
    )
    initial_delay_seconds: float = Field(
        default=0.5,
        ge=0.0,
        description="Seconds to wait before the second attempt",
    )
    backoff_multiplier: float = Field(
        default=2.0,
        ge=1.0,
        description="Multiplicative growth factor for successive delays",
    )
    max_delay_seconds: float = Field(
        default=30.0,
        ge=0.0,
        description="Maximum seconds to wait between any two attempts",
    )
    retryable_codes: set[ToolErrorCode] | None = Field(
        default=None,
        description=(
            "Error codes that should trigger a retry. "
            "None means use RETRYABLE_BY_DEFAULT."
        ),
    )

    def should_retry(self, error_code: ToolErrorCode, attempt: int) -> bool:
        """Decide whether another attempt should be made.

        Args:
            error_code: The error code from the failed attempt.
            attempt:    The attempt number that just failed (1-based).

        Returns:
            True if a retry is warranted.
        """
        if attempt >= self.max_attempts:
            return False
        return is_retryable(error_code, self.retryable_codes)

    def delay_for(self, attempt: int) -> float:
        """Return the delay in seconds before attempt ``attempt + 1``.

        Args:
            attempt: The attempt number that just completed (1-based).

        Returns:
            Seconds to wait; 0.0 if no further attempt will occur.
        """
        if attempt >= self.max_attempts:
            return 0.0
        raw = self.initial_delay_seconds * (self.backoff_multiplier ** (attempt - 1))
        return min(raw, self.max_delay_seconds)


# ---------------------------------------------------------------------------
# Sentinels
# ---------------------------------------------------------------------------

# No-retry policy — used by built-in tools and as the default.
NO_RETRY = RetryPolicy(max_attempts=1)

# Sensible default for tools that can tolerate transient failures.
DEFAULT_RETRY = RetryPolicy(
    max_attempts=3,
    initial_delay_seconds=0.5,
    backoff_multiplier=2.0,
    max_delay_seconds=10.0,
)
