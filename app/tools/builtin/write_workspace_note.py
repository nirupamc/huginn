"""Built-in write_workspace_note tool (M4 approval demo).

A *harmless* side-effecting tool used to demonstrate the approval gate.  It
writes a single text file into the configured workspace, reusing the same
path-traversal safety as read_file so approval can never be used to bypass
workspace confinement.

Metadata:
    read_only         = False
    requires_approval = True          → default policy returns ASK
    risk_level        = MEDIUM
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Type

from pydantic import BaseModel, Field

from app.config import settings
from app.tools.base import BaseTool, ToolRisks
from app.tools.errors import ToolErrorCode
from app.tools.retry import NO_RETRY, RetryPolicy


class WriteNoteArgs(BaseModel):
    """Arguments for the write_workspace_note tool."""

    path: str = Field(
        ...,
        min_length=1,
        description="Relative path of the file to create/overwrite in the workspace",
    )
    content: str = Field(default="", description="Text body to write")


def _resolve_safe_path(workspace: Path, relative: str) -> Optional[Path]:
    """Resolve *relative* under *workspace*, rejecting traversal/absolute paths."""
    base = workspace.resolve()
    candidate = (base / relative).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    return candidate


class WriteWorkspaceNoteTool(BaseTool):
    """Write a text note into the workspace (requires human approval)."""

    def __init__(self, workspace_path: Path | None = None) -> None:
        self._workspace = Path(workspace_path or settings.workspace_path)

    @property
    def name(self) -> str:
        return "write_workspace_note"

    @property
    def description(self) -> str:
        return (
            "Create or overwrite a text file in the workspace with the given content. "
            "This action has side effects and requires human approval."
        )

    @property
    def args_model(self) -> Type[BaseModel]:
        return WriteNoteArgs

    @property
    def read_only(self) -> bool:
        return False

    @property
    def requires_approval(self) -> bool:
        return True

    @property
    def risk_level(self) -> ToolRisks:
        return ToolRisks.MEDIUM

    @property
    def retry_policy(self) -> RetryPolicy:
        return NO_RETRY

    async def execute(self, arguments: dict[str, Any]) -> Any:
        relative: str = arguments.get("path", "")
        if not relative or not relative.strip():
            return self._fail("Missing required argument: 'path'", ToolErrorCode.INVALID_ARGUMENTS)

        safe_path = _resolve_safe_path(self._workspace, relative)
        if safe_path is None:
            return self._fail(
                f"Path traversal rejected: '{relative}' escapes the workspace",
                ToolErrorCode.PERMISSION_DENIED,
            )

        content = arguments.get("content", "")
        try:
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            safe_path.write_text(content, encoding="utf-8")
        except PermissionError:
            return self._fail(f"Permission denied writing: '{relative}'", ToolErrorCode.PERMISSION_DENIED)
        except OSError as exc:
            return self._fail(f"OS error writing '{relative}': {exc}", ToolErrorCode.EXECUTION_ERROR)

        from app.tools.base import ToolResult

        return ToolResult.ok(
            output=f"Wrote note to {relative} ({len(content)} chars)",
            metadata={"path": relative, "size_bytes": len(content)},
        )

    @staticmethod
    def _fail(error: str, code: ToolErrorCode):
        from app.tools.base import ToolResult

        return ToolResult.fail(error, metadata={"error_code": code})
