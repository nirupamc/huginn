"""Built-in read_file tool — M1 migration.

Uses a typed ``ReadFileArgs`` Pydantic model.

Security constraints unchanged from M0:
- path traversal rejected
- absolute external paths rejected

Error classification (M1):
    traversal / absolute external path → PERMISSION_DENIED
    missing file                        → NOT_FOUND
    OS / decode error                   → EXECUTION_ERROR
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


class ReadFileArgs(BaseModel):
    """Arguments for the read_file tool."""

    path: str = Field(
        ...,
        min_length=1,
        description="Relative path to the file within the workspace, e.g. 'alpha.txt'",
    )


# ---------------------------------------------------------------------------
# Path safety helper (unchanged from M0)
# ---------------------------------------------------------------------------


def _resolve_safe_path(workspace: Path, relative: str) -> Path | None:
    workspace = workspace.resolve()
    try:
        candidate = (workspace / relative).resolve()
    except (ValueError, OSError):
        return None
    try:
        candidate.relative_to(workspace)
    except ValueError:
        return None
    return candidate


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


class ReadFileTool(BaseTool):
    """Read a UTF-8 text file from the workspace directory."""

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
    def read_only(self) -> bool:
        return True

    @property
    def args_model(self) -> Type[BaseModel]:
        return ReadFileArgs

    @property
    def retry_policy(self) -> RetryPolicy:
        return NO_RETRY

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        relative: str = arguments.get("path", "")
        if not relative or not relative.strip():
            return ToolResult.fail(
                "Missing required argument: 'path'",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS},
            )

        safe_path = _resolve_safe_path(self._workspace, relative)
        if safe_path is None:
            return ToolResult.fail(
                f"Path traversal rejected: '{relative}' escapes the workspace",
                metadata={"error_code": ToolErrorCode.PERMISSION_DENIED},
            )

        if not safe_path.exists():
            return ToolResult.fail(
                f"File not found: '{relative}'",
                metadata={"error_code": ToolErrorCode.NOT_FOUND},
            )

        if not safe_path.is_file():
            return ToolResult.fail(
                f"Path is not a regular file: '{relative}'",
                metadata={"error_code": ToolErrorCode.NOT_FOUND},
            )

        try:
            content = safe_path.read_text(encoding="utf-8")
        except PermissionError:
            return ToolResult.fail(
                f"Permission denied reading: '{relative}'",
                metadata={"error_code": ToolErrorCode.PERMISSION_DENIED},
            )
        except OSError as exc:
            return ToolResult.fail(
                f"OS error reading '{relative}': {exc}",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR},
            )

        return ToolResult.ok(
            output=content,
            metadata={"path": relative, "size_bytes": safe_path.stat().st_size},
        )
