"""Tool registry for Huginn.

The registry is the single source of truth for all tools available to the
agent.  It is populated at startup and consulted by the runtime to resolve
tool actions and to build the tool list passed to the model.
"""

from __future__ import annotations

from app.models.base import ToolSchema
from app.tools.base import BaseTool


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------


class ToolNotFoundError(KeyError):
    """Raised when the registry is asked for a tool it does not know."""

    def __init__(self, name: str) -> None:
        super().__init__(f"Tool not found in registry: '{name}'")
        self.tool_name = name


class DuplicateToolError(ValueError):
    """Raised when a tool with the same name is registered twice."""

    def __init__(self, name: str) -> None:
        super().__init__(f"A tool named '{name}' is already registered")
        self.tool_name = name


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ToolRegistry:
    """Holds and serves all registered tools.

    Usage::

        registry = ToolRegistry()
        registry.register(CalculatorTool())
        tool = registry.get("calculator")
        schemas = registry.schemas()
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    # ---------------------------------------------------------------- write

    def register(self, tool: BaseTool) -> None:
        """Add a tool to the registry.

        Args:
            tool: Any ``BaseTool`` subclass instance.

        Raises:
            DuplicateToolError: If a tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise DuplicateToolError(tool.name)
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """Remove a tool by name (used for MCP discovery refreshes, M7).

        Raises:
            ToolNotFoundError: If no tool with that name exists.
        """
        if name not in self._tools:
            raise ToolNotFoundError(name)
        del self._tools[name]

    # ----------------------------------------------------------------- read

    def get(self, name: str) -> BaseTool:
        """Return the tool registered under *name*.

        Raises:
            ToolNotFoundError: If no tool with that name exists.
        """
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFoundError(name)
        return tool

    def list(self) -> list[BaseTool]:
        """Return all registered tools in registration order."""
        return list(self._tools.values())

    def schemas(self) -> list[ToolSchema]:
        """Return ``ToolSchema`` objects for all registered tools.

        These schemas are forwarded to the model provider so the model can
        select which tool to call.
        """
        return [tool.schema for tool in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
