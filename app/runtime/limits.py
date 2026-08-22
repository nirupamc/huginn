"""Runtime limits configuration.

These values cap resource usage for a single Run.  They are read from
``app.config.settings`` at construction time but can be overridden for
testing or per-run customisation.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.config import settings


class RuntimeLimits(BaseModel):
    """Limits applied to a single agent Run.

    Attributes:
        max_steps:             Maximum number of Steps before the Run is
                               forced to terminate.
        model_timeout_seconds: HTTP timeout for a single model request.
        tool_timeout_seconds:  Wall-clock timeout for a single tool execution.
    """

    max_steps: int = Field(
        default_factory=lambda: settings.max_steps,
        ge=1,
        description="Maximum reasoning steps per Run",
    )
    model_timeout_seconds: int = Field(
        default_factory=lambda: settings.model_timeout_seconds,
        ge=1,
        description="Timeout in seconds for each model call",
    )
    tool_timeout_seconds: int = Field(
        default_factory=lambda: settings.tool_timeout_seconds,
        ge=1,
        description="Timeout in seconds for each tool execution",
    )


# Default instance — used by the engine when no explicit limits are supplied.
DEFAULT_LIMITS = RuntimeLimits()
