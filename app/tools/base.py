"""Tool abstraction for Huginn — M1 strengthened contract.

Changes from M0:
- ``BaseTool`` exposes an optional ``args_model`` property (Pydantic BaseModel
  subclass) so the executor can validate arguments before calling ``execute()``.
- ``BaseTool`` exposes an optional ``retry_policy`` property so individual tools
  can declare their own retry behavior.
- ``BaseTool.schema`` may now be derived from ``args_model`` automatically
  via the ``schema_from_args`` helper; tools can still override it manually.
- ``ToolResult`` is unchanged — tools continue to return it from ``execute()``.
- All M0 behavior is preserved: ``execute()`` still accepts ``dict[str, Any]``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Optional, Type

from pydantic import BaseModel, Field

from app.models.base import ToolSchema
from app.tools.retry import NO_RETRY, RetryPolicy


# ---------------------------------------------------------------------------
# ToolResult  (unchanged from M0 — kept here for single-import convenience)
# ---------------------------------------------------------------------------


class ToolResult(BaseModel):
    """Normalised outcome of a single tool execution attempt.

    Tools always return a ``ToolResult``.  Failures are signalled through
    ``success=False`` and a non-empty ``error`` message — never by raising.
    """

    success: bool = Field(..., description="True if the tool ran without errors")
    output: Optional[str] = Field(default=None)
    error: Optional[str] = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, output: str, metadata: dict[str, Any] | None = None) -> "ToolResult":
        return cls(success=True, output=output, metadata=metadata or {})

    @classmethod
    def fail(cls, error: str, metadata: dict[str, Any] | None = None) -> "ToolResult":
        return cls(success=False, error=error, metadata=metadata or {})


# ---------------------------------------------------------------------------
# Schema helper
# ---------------------------------------------------------------------------


def schema_from_args(
    name: str,
    description: str,
    args_model: Type[BaseModel],
) -> ToolSchema:
    """Generate a ``ToolSchema`` from a Pydantic argument model.

    Uses ``model_json_schema()`` so the schema is always in sync with the
    model and does not need to be maintained separately.

    Args:
        name:        Tool name.
        description: Tool description.
        args_model:  A ``BaseModel`` subclass whose fields describe arguments.

    Returns:
        A ``ToolSchema`` ready for the registry and model provider.
    """
    raw = args_model.model_json_schema()
    # Strip Pydantic's $defs / title metadata that the model doesn't need.
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": raw.get("properties", {}),
        "required": raw.get("required", []),
    }
    return ToolSchema(name=name, description=description, parameters=parameters)


# ---------------------------------------------------------------------------
# BaseTool
# ---------------------------------------------------------------------------


class ToolRisks(str, Enum):
    """Lightweight, coarse risk tier for M4 approval policy.

    Kept intentionally small (LOW/MEDIUM/HIGH/MEDIUM). Tools default to LOW.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class BaseTool(ABC):
    """Abstract base class for all Huginn tools.

    Subclasses MUST provide:
        name        — unique identifier used by the action contract
        description — plain-language description sent to the model
        execute()   — async callable that returns a ToolResult

    Subclasses SHOULD provide:
        args_model  — Pydantic BaseModel subclass for argument validation
                      (enables automatic schema generation and pre-execution
                      validation by the executor)

    Subclasses MAY provide:
        schema      — override for custom ToolSchema (falls back to
                      auto-generation from args_model if not overridden)
        retry_policy — per-tool retry configuration (defaults to NO_RETRY)

    M4 approval metadata (all optional, default to the safest value):
        read_only        — True when the tool performs no side effects (ALLOW)
        requires_approval — True when the tool's side effects demand a human ok (ASK)
        risk_level       — coarse tier (low/medium/high) surfaced to approvers
        forbidden        — True to force a policy DENY (e.g. a tool that should
                           never run)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human/model-readable description."""

    @property
    def read_only(self) -> bool:
        """True when this tool performs no persistent side effects."""
        return False

    @property
    def requires_approval(self) -> bool:
        """True when executing this tool requires an explicit human decision."""
        return False

    @property
    def risk_level(self) -> ToolRisks:
        return ToolRisks.LOW

    @property
    def forbidden(self) -> bool:
        """True to force the policy to DENY this tool unconditionally."""
        return False

    @property
    def args_model(self) -> Optional[Type[BaseModel]]:
        """Pydantic model class describing the tool's arguments.

        When provided, the executor validates raw arguments against this
        model before calling ``execute()``.  Override in subclasses.
        """
        return None

    @property
    def schema(self) -> ToolSchema:
        """ToolSchema for the registry and model provider.

        Defaults to auto-generation from ``args_model`` if available,
        otherwise returns an empty parameters schema.
        Override for custom parameter descriptions.
        """
        if self.args_model is not None:
            return schema_from_args(self.name, self.description, self.args_model)
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters={"type": "object", "properties": {}, "required": []},
        )

    @property
    def retry_policy(self) -> RetryPolicy:
        """Retry policy for this tool.  Defaults to no retries."""
        return NO_RETRY

    @property
    def source_metadata(self) -> Optional[dict]:
        """Provenance metadata for inspection (§34 registry source tracking).

        ``None`` for built-in tools; MCP adapters return
        ``{"source": "mcp", "server": ..., "remote_tool": ...}``.
        """
        return None

    @abstractmethod
    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Run the tool with the supplied arguments.

        The executor pre-validates arguments against ``args_model`` before
        calling this method, so implementations may assume the basic shape
        is correct.  They must still handle domain errors (e.g. file not
        found) and return ``ToolResult.fail()`` rather than raising.

        Args:
            arguments: Pre-validated argument dictionary.

        Returns:
            ``ToolResult`` indicating success or failure.
        """
