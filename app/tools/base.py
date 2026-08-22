"""Tool abstraction for Huginn.

Every built-in and future user-defined tool must conform to the ``BaseTool``
interface.  Tools communicate success and failure through ``ToolResult`` —
they must never raise exceptions that propagate to the runtime.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.models.base import ToolSchema


# ---------------------------------------------------------------------------
# ToolResult
# ---------------------------------------------------------------------------


class ToolResult(BaseModel):
    """Normalised outcome of a tool execution.

    Tools always return a ``ToolResult``.  Failures are signalled through
    ``success=False`` and a non-empty ``error`` message — never by raising
    an unhandled exception.
    """

    success: bool = Field(..., description="True if the tool ran without errors")
    output: Optional[str] = Field(
        default=None,
        description="Primary string output (populated on success)",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message (populated on failure)",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra structured data (e.g. file size, row count)",
    )

    @classmethod
    def ok(cls, output: str, metadata: dict[str, Any] | None = None) -> "ToolResult":
        """Convenience constructor for a successful result."""
        return cls(success=True, output=output, metadata=metadata or {})

    @classmethod
    def fail(cls, error: str, metadata: dict[str, Any] | None = None) -> "ToolResult":
        """Convenience constructor for a failed result."""
        return cls(success=False, error=error, metadata=metadata or {})


# ---------------------------------------------------------------------------
# BaseTool
# ---------------------------------------------------------------------------


class BaseTool(ABC):
    """Abstract base class for all Huginn tools.

    Subclasses must provide:
    * ``name``        — unique identifier used by the action contract
    * ``description`` — plain-language description sent to the model
    * ``schema``      — ``ToolSchema`` describing acceptable arguments
    * ``execute()``   — async callable that returns a ``ToolResult``
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier (must match the action contract)."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human/model-readable description of what this tool does."""

    @property
    @abstractmethod
    def schema(self) -> ToolSchema:
        """JSON-Schema-backed description of the tool's arguments."""

    @abstractmethod
    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Run the tool with the supplied arguments.

        Implementations must catch all expected exceptions internally and
        return a ``ToolResult.fail(...)`` rather than propagating them.

        Args:
            arguments: Validated argument dictionary from the action payload.

        Returns:
            ``ToolResult`` indicating success or failure.
        """
