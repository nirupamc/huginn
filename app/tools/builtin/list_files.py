"""Built-in list_files tool — M1 migration.

Uses a typed ``ListFilesArgs`` Pydantic model.

Error classification (M1):
    external path / traversal → PERMISSION_DENIED
    missing directory          → NOT_FOUND
    OS error during listing    → EXECUTION_ERROR
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Type

from pydantic import BaseModel, Field

from app.config import settings
from app.tools.base import BaseTool, ToolResult
from app.tools.errors import ToolErrorCode
from app.tools.retry import NO_RETRY, RetryPolicy


# ---------------------------------------------------------------------------
# Typed argument model
# ---------------------------------------------------------------------------


class ListFilesArgs(BaseModel):
    """Arguments for the list_files tool."""

    path: str = Field(
        default=".",
        description="Sub-directory to list (relative to workspace root). Defaults to '.'",
    )
    recursive: bool = Field(
        default=False,
        description="Whether to recurse into sub-directories.",
    )


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


class ListFilesTool(BaseTool):
    """List files in the workspace directory."""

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
    def read_only(self) -> bool:
        return True

    @property
    def args_model(self) -> Type[BaseModel]:
        return ListFilesArgs

    @property
    def retry_policy(self) -> RetryPolicy:
        return NO_RETRY

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        relative: str = arguments.get("path", ".") or "."
        recursive: bool = bool(arguments.get("recursive", False))

        workspace = self._workspace.resolve()

        try:
            target = (workspace / relative).resolve()
        except (ValueError, OSError) as exc:
            return ToolResult.fail(
                f"Invalid path: {exc}",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS},
            )

        try:
            target.relative_to(workspace)
        except ValueError:
            return ToolResult.fail(
                f"Path traversal rejected: '{relative}' escapes the workspace",
                metadata={"error_code": ToolErrorCode.PERMISSION_DENIED},
            )

        if not target.exists():
            return ToolResult.fail(
                f"Directory not found: '{relative}'",
                metadata={"error_code": ToolErrorCode.NOT_FOUND},
            )

        if not target.is_dir():
            return ToolResult.fail(
                f"Path is not a directory: '{relative}'",
                metadata={"error_code": ToolErrorCode.NOT_FOUND},
            )

        try:
            if recursive:
                entries = sorted(p for p in target.rglob("*") if p.is_file())
            else:
                entries = sorted(p for p in target.iterdir() if p.is_file())
        except OSError as exc:
            return ToolResult.fail(
                f"Error listing directory: {exc}",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR},
            )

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
