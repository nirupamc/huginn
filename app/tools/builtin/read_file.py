"""Built-in read_file tool.

Reads a UTF-8 text file from the configured workspace directory.

Security: path traversal is rejected — the resolved absolute path must
remain inside the workspace root.  Absolute paths and ``..`` segments that
escape the workspace are blocked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import settings
from app.models.base import ToolSchema
from app.tools.base import BaseTool, ToolResult


def _resolve_safe_path(workspace: Path, relative: str) -> Path | None:
    """Resolve *relative* against *workspace* and verify containment.

    Returns the resolved ``Path`` if it is inside ``workspace``, or
    ``None`` if the path would escape the workspace.
    """
    workspace = workspace.resolve()
    try:
        candidate = (workspace / relative).resolve()
    except (ValueError, OSError):
        return None

    # Path.is_relative_to is available in Python 3.9+
    try:
        candidate.relative_to(workspace)
    except ValueError:
        return None

    return candidate


class ReadFileTool(BaseTool):
    """Read a UTF-8 text file from the workspace directory.

    Arguments:
        path (str): Relative path to the file within the workspace.
    """

    def __init__(self, workspace_path: Path | None = None) -> None:
        self._workspace = Path(workspace_path or settings.workspace_path)

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return (
            "Read the contents of a text file from the workspace directory. "
            "The path must be relative to the workspace root. "
            "Path traversal (e.g. '../') is not permitted."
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
                        "description": "Relative path to the file, e.g. 'alpha.txt'",
                    }
                },
                "required": ["path"],
            },
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        relative: str = arguments.get("path", "")
        if not relative or not relative.strip():
            return ToolResult.fail("Missing required argument: 'path'")

        safe_path = _resolve_safe_path(self._workspace, relative)
        if safe_path is None:
            return ToolResult.fail(
                f"Path traversal rejected: '{relative}' escapes the workspace"
            )

        if not safe_path.exists():
            return ToolResult.fail(f"File not found: '{relative}'")

        if not safe_path.is_file():
            return ToolResult.fail(f"Path is not a regular file: '{relative}'")

        try:
            content = safe_path.read_text(encoding="utf-8")
        except PermissionError:
            return ToolResult.fail(f"Permission denied reading: '{relative}'")
        except OSError as exc:
            return ToolResult.fail(f"OS error reading '{relative}': {exc}")

        return ToolResult.ok(
            output=content,
            metadata={"path": relative, "size_bytes": safe_path.stat().st_size},
        )
