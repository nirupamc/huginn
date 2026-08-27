"""Standard runtime wiring shared by the CLI and API (M2).

Centralises construction of the tool registry and executor so the CLI and API
use identical tool sets and timeouts.
"""

from __future__ import annotations

from typing import Optional

from app.runtime.limits import DEFAULT_LIMITS, RuntimeLimits
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry


def build_standard_registry(workspace_path=None) -> ToolRegistry:
    """Build a registry with the built-in Huginn tools."""
    from app.config import settings
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool
    from app.tools.builtin.write_workspace_note import WriteWorkspaceNoteTool

    ws = workspace_path or settings.workspace_path
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(ReadFileTool(workspace_path=ws))
    registry.register(ListFilesTool(workspace_path=ws))
    registry.register(WriteWorkspaceNoteTool(workspace_path=ws))
    return registry


def build_standard_executor(
    registry: ToolRegistry,
    limits: Optional[RuntimeLimits] = None,
) -> ToolExecutor:
    """Build a ToolExecutor for the standard registry."""
    l = limits or DEFAULT_LIMITS
    return ToolExecutor(
        registry=registry,
        default_timeout_seconds=l.tool_timeout_seconds,
    )
