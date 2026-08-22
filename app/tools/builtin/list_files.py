"""Built-in list_files tool.

Lists files inside the configured workspace directory.

Behaviour:
* Non-recursive by default; pass ``recursive=true`` to include sub-directories.
* Only operates inside the workspace root — directory traversal is rejected.
* Returns a newline-separated list of relative paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import settings
from app.models.base import ToolSchema
from app.tools.base import BaseTool, ToolResult


class ListFilesTool(BaseTool):
    """List files in the workspace directory.

    Arguments:
        path      (str,  optional): Sub-directory within the workspace to list.
                                    Defaults to the workspace root.
        recursive (bool, optional): Whether to list files recursively.
                                    Defaults to False.
    """

    def __init__(self, workspace_path: Path | None = None) -> None:
        self._workspace = Path(workspace_path or settings.workspace_path)

    @property
    def name(self) -> str:
        return "list_files"

    @property
    def description(self) -> str:
        return (
            "List files in the workspace directory. "
            "Pass 'path' to list a specific sub-directory (relative to workspace). "
            "Pass 'recursive': true to include nested files."
        )

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Sub-directory to list (relative to workspace root). Defaults to '.'",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Whether to recurse into sub-directories. Defaults to false.",
                    },
                },
                "required": [],
            },
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        relative: str = arguments.get("path", ".") or "."
        recursive: bool = bool(arguments.get("recursive", False))

        workspace = self._workspace.resolve()

        # Resolve the target directory and verify it stays inside the workspace.
        try:
            target = (workspace / relative).resolve()
        except (ValueError, OSError) as exc:
            return ToolResult.fail(f"Invalid path: {exc}")

        try:
            target.relative_to(workspace)
        except ValueError:
            return ToolResult.fail(
                f"Path traversal rejected: '{relative}' escapes the workspace"
            )

        if not target.exists():
            return ToolResult.fail(f"Directory not found: '{relative}'")

        if not target.is_dir():
            return ToolResult.fail(f"Path is not a directory: '{relative}'")

        try:
            if recursive:
                entries = sorted(
                    p for p in target.rglob("*") if p.is_file()
                )
            else:
                entries = sorted(
                    p for p in target.iterdir() if p.is_file()
                )
        except OSError as exc:
            return ToolResult.fail(f"Error listing directory: {exc}")

        # Return paths relative to the workspace for readability.
        rel_paths = [str(p.relative_to(workspace)) for p in entries]

        if not rel_paths:
            return ToolResult.ok(
                output="(no files found)",
                metadata={"count": 0, "recursive": recursive},
            )

        return ToolResult.ok(
            output="\n".join(rel_paths),
            metadata={"count": len(rel_paths), "recursive": recursive},
        )
