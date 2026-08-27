"""Integration of the MCP layer with Huginn's runtime (M7).

The single architectural entry point::

    registry = await attach_mcp_tools(manager, registry)

which registers one :class:`MCPToolAdapter` per discovered tool into a
NORMAL :class:`~app.tools.registry.ToolRegistry` — never overwriting an
existing tool.  From that point on, MCP tools are indistinguishable from
built-ins for ApprovalPolicy, ToolExecutor, telemetry and evaluation.

``AppContext.abuild_engine`` composes this so CLI/API/evaluation
automatically see configured MCP tools; plain ``build_engine`` remains
synchronous and MCP-free for existing callers.
"""

from __future__ import annotations

import logging

from app.mcp.manager import MCPManager
from app.tools.registry import ToolRegistry

logger = logging.getLogger("huginn.mcp")


async def attach_mcp_tools(
    manager: MCPManager,
    registry: ToolRegistry,
) -> list[str]:
    """Sync the registry with discovered MCP tools (idempotent).

    * registers one :class:`MCPToolAdapter` per newly discovered tool
    * removes previously-registered MCP adapters whose tool disappeared
      from its server (refresh semantics, §33)
    * never touches built-in tools and never overwrites an existing name

    Returns the list of MCP tool names registered after the sync.  Servers
    that are offline degrade without failing (unless ``required``).
    """
    await manager.discover_all()

    discovered = {d.registry_name: d for d in manager.all_tools()}

    # Remove stale MCP-sourced adapters only (source tracking, §34).
    removed: list[str] = []
    for tool in list(registry.list()):
        meta = getattr(tool, "source_metadata", None)
        if not meta or meta.get("source") != "mcp":
            continue
        if tool.name not in discovered:
            try:
                registry.unregister(tool.name)
                removed.append(tool.name)
            except Exception:  # noqa: BLE001 — sync must be robust
                logger.warning("failed to unregister stale MCP tool %r", tool.name)
    if removed:
        logger.info("Removed %d stale MCP tool(s): %s", len(removed), removed)

    # Add / keep current tools.
    registered: list[str] = []
    for registry_name, definition in sorted(discovered.items()):
        if registry_name in registry:
            # Already present (unchanged adapter object is fine).
            existing = registry.get(registry_name)
            meta = getattr(existing, "source_metadata", None) or {}
            if meta.get("remote_tool") == definition.remote_name:
                registered.append(registry_name)
                continue
            logger.warning(
                "skipping MCP tool %r — name already registered by another tool",
                registry_name,
            )
            continue
        config = manager.get_config(definition.server_name)
        adapter = _adapter_for(manager, definition, config)
        try:
            registry.register(adapter)
            registered.append(registry_name)
        except Exception:  # noqa: BLE001 — never overwrite silently (§15)
            logger.warning(
                "could not register MCP tool %r (duplicate?)", registry_name
            )

    newly = [n for n in registered]
    if newly:
        logger.info("MCP registry sync complete: %d tool(s) active", len(newly))
    return registered


def _adapter_for(manager: MCPManager, definition, config):
    from app.mcp.adapter import MCPToolAdapter

    return MCPToolAdapter(
        manager=manager,
        definition=definition,
        config=config,
        telemetry_service=getattr(manager, "_telemetry", None),
    )
