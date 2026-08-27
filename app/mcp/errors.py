"""MCP-specific exceptions.

The adapter maps these onto Huginn's standard tool error taxonomy; raw SDK
exceptions never escape into the ToolExecutor.
"""

from __future__ import annotations


class MCPError(Exception):
    """Base class for MCP integration errors."""


class MCPConfigError(MCPError):
    """Invalid MCP server configuration (fails clearly before startup use)."""


class MCPConnectionError(MCPError):
    """Could not connect to / communicate with an MCP server.

    Mapped to ``TEMPORARY_FAILURE`` — a server may come back.
    """


class MCPConnectionClosedError(MCPConnectionError):
    """An established connection was closed by the server/transport."""


class MCPTimeoutError(MCPError):
    """A client-level MCP operation exceeded its timeout."""


class MCPToolNotFoundError(MCPError):
    """The remote server no longer exposes the requested tool."""
