"""MCP domain models — typed server configuration and call results.

Nothing here depends on the official SDK: the rest of Huginn sees only these
neutral shapes (the SDK is contained inside ``app.mcp.client``).
"""

from __future__ import annotations

import re
import sys
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


class MCPTransport(str, Enum):
    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable_http"


# Safe registry-name fragment: alphanumerics, dash, underscore.
_NAME_RE = re.compile(r"[^A-Za-z0-9_\-]")


def sanitize_name_fragment(value: str) -> str:
    """Reduce a server/tool name to a safe registry-name fragment.

    Dots are replaced with underscores; every other unsafe character becomes
    an underscore.  Deterministic and collision-free for distinct inputs
    that differ only in unsafe characters is not guaranteed — but combined
    with the ``mcp.<server>.<tool>`` namespace this matches the documented
    Huginn convention.
    """
    cleaned = _NAME_RE.sub("_", value.strip())
    return cleaned or "unnamed"


class ToolPolicy(BaseModel):
    """Local, authoritative approval metadata for ONE remote tool (§24).

    Remote descriptions/annotations are advisory only — this local policy is
    what Huginn's ApprovalPolicy actually enforces.
    """

    tool: str = Field(min_length=1)
    risk_level: Literal["low", "medium", "high"] = "medium"
    requires_approval: Optional[bool] = None   # None → conservative default
    read_only: Optional[bool] = None           # None → derived conservatively
    forbidden: bool = False


class MCPServerConfig(BaseModel):
    """Typed configuration for one MCP server.

    Stdio servers require ``command`` (+ optional ``args`` / ``env`` /
    ``cwd``); Streamable-HTTP servers require a valid ``url``.  ``required``
    (default False) controls whether startup tolerates the server being
    offline (§30).
    """

    name: str = Field(min_length=1)
    transport: MCPTransport
    enabled: bool = True
    required: bool = False

    # stdio
    command: Optional[str] = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)      # merged over a
    cwd: Optional[str] = None                              # minimal safe base

    # streamable_http
    url: Optional[str] = None
    headers: dict[str, str] = Field(default_factory=dict)  # never logged/persisted raw
    timeout_seconds: float = Field(default=30.0, gt=0)

    # Local, authoritative approval metadata per remote tool (§24).
    tool_policies: list[ToolPolicy] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name_not_whitespace(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("server name must not be blank")
        return v.strip()

    def validate_semantics(self) -> None:
        """Cross-field validation with clear messages (§54)."""
        if self.transport is MCPTransport.STDIO:
            if not self.command:
                raise ValueError(
                    f"stdio server {self.name!r} requires 'command'"
                )
            if self.url:
                raise ValueError(
                    f"stdio server {self.name!r} must not define 'url'"
                )
        else:
            if not self.url:
                raise ValueError(
                    f"streamable_http server {self.name!r} requires 'url'"
                )
            lowered = self.url.lower()
            if not (lowered.startswith("http://") or lowered.startswith("https://")):
                raise ValueError(
                    f"streamable_http server {self.name!r} url must start with "
                    f"http:// or https:// (got {self.url!r})"
                )
            if self.command:
                raise ValueError(
                    f"streamable_http server {self.name!r} must not define 'command'"
                )

    # ----------------------------------------------------------- namespacing

    @property
    def namespace(self) -> str:
        return sanitize_name_fragment(self.name)

    @property
    def resolved_command(self) -> Optional[str]:
        """Resolve a bare ``python``/``python3`` command to the running
        interpreter so stdio servers execute inside the same environment as
        Huginn (its dependencies are guaranteed present there).  Any other
        command is returned unchanged.
        """
        if self.command is None:
            return None
        base = self.command.strip().lower()
        if Path(base).name in {"python", "python3", "python.exe", "python3.exe"}:
            return sys.executable
        return self.command

    def registry_tool_name(self, remote_tool_name: str) -> str:
        """Deterministic registry name: ``mcp.<server>.<tool>`` (§15)."""
        return f"mcp.{self.namespace}.{sanitize_name_fragment(remote_tool_name)}"

    def policy_for(self, remote_tool_name: str) -> ToolPolicy | None:
        for policy in self.tool_policies:
            if policy.tool == remote_tool_name:
                return policy
        return None


class MCPToolDefinition(BaseModel):
    """One discovered remote tool, SDK-neutral."""

    server_name: str
    remote_name: str
    registry_name: str                       # mcp.<server>.<tool>
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    annotations: dict[str, Any] = Field(default_factory=dict)  # advisory only

    # Advisory hints ingested from annotations — never used as authorization.
    read_only_hint: Optional[bool] = None
    destructive_hint: Optional[bool] = None


class MCPToolCallResult(BaseModel):
    """Normalised outcome of one remote tool call."""

    success: bool
    text_parts: list[str] = Field(default_factory=list)
    structured_content: Optional[Any] = None     # JSON-compatible value or None
    is_error: bool = False
    error_message: Optional[str] = None
    result_kind: Literal["complete", "input_required"] = "complete"


class MCPServerStatus(BaseModel):
    """Runtime status of one configured server (safe to expose via API)."""

    name: str
    transport: MCPTransport
    enabled: bool
    required: bool
    status: Literal["connected", "degraded", "disabled", "failed"]
    tool_count: int = 0
    protocol_version: Optional[str] = None
    server_info: Optional[str] = None
    last_discovered_at: Optional[datetime] = None
    discovery_latency_ms: Optional[float] = None
    last_error: Optional[str] = None

    @staticmethod
    def _ts(value: Optional[datetime]) -> Optional[datetime]:
        return value


class MCPDiscoveryInfo(BaseModel):
    """Process-local discovery snapshot for one server."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    server_name: str
    protocol_version: Optional[str] = None
    server_info: Optional[str] = None
    tools: list[MCPToolDefinition] = Field(default_factory=list)
    discovered_at: datetime = Field(default_factory=_now)
    latency_ms: Optional[float] = None
    error: Optional[str] = None


_ = Any, Optional
