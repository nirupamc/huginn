"""M7 — Model Context Protocol integration.

MCP extends Huginn's :class:`~app.tools.registry.ToolRegistry`.  It does NOT
bypass or replace ``ToolExecutor``, the approval policy, persistence,
telemetry, or evaluation: discovered MCP tools become ordinary
:class:`~app.tools.base.BaseTool` implementations (``MCPToolAdapter``) and
flow through exactly the same validation / timeout / retry / approval /
telemetry paths as built-in tools.

Module map:

* ``models``   — typed server configuration + discovery/call result models
* ``config``   — JSON config loading/validation with env-var substitution
* ``client``   — ``MCPClient`` protocol; official SDK contained at this boundary
* ``manager``  — server lifecycle, discovery cache, refresh, call routing
* ``adapter``  — BaseTool adapter (JSON Schema validation strategy)
* ``errors``   — MCP-specific exception hierarchy
"""

from app.mcp.models import (  # noqa: F401
    MCPToolCallResult,
    MCPToolDefinition,
    MCPServerConfig,
    MCPTransport,
)
