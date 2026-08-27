"""Focused regression test for CLI approve/deny commands.

Tests that the CLI approve and deny commands work correctly by
setting up an approval request and then invoking the CLI to decide.
"""

from __future__ import annotations

import pytest

from app.approvals.models import ApprovalStatus
from app.cli import _decide_command
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.tasks.models import RunStatus
from app.tools.base import BaseTool, ToolResult, ToolRisks
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from tests.fakes import MockModelProvider, make_tool_response


def _make_engine(
    ctx,
    provider,
    workspace: "Path | None" = None,
    limits: RuntimeLimits | None = None,
    registry: ToolRegistry | None = None,
    memory_provider=None,
    extra_tools: list[BaseTool] | None = None,
) -> AgentEngine:
    limits = limits or RuntimeLimits(max_steps=10, model_timeout_seconds=5, tool_timeout_seconds=5)
    if registry is None:
        from app.tools.builtin.calculator import CalculatorTool
        from app.tools.builtin.list_files import ListFilesTool
        from app.tools.builtin.read_file import ReadFileTool

        registry = ToolRegistry()
        registry.register(CalculatorTool())
        registry.register(ReadFileTool(workspace_path=workspace))
        registry.register(ListFilesTool(workspace_path=workspace))
        for tool in extra_tools or []:
            registry.register(tool)

    executor = ToolExecutor(registry=registry, default_timeout_seconds=limits.tool_timeout_seconds)
    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        memory_provider=memory_provider or ctx.memory_provider,
        memory_service=ctx.memory_service,
        approval_service=getattr(ctx, "approval_service", None),
        limits=limits,
    )
    return engine


def _note_tool() -> BaseTool:
    class CountingWriteTool(BaseTool):
        def __init__(self) -> None:
            self.call_count = 0
            self.seen_arguments: list[dict] = []

        @property
        def name(self) -> str:
            return "write_workspace_note"

        @property
        def description(self) -> str:
            return "Writes a note into the workspace. Requires approval."

        @property
        def requires_approval(self) -> bool:
            return True

        @property
        def risk_level(self) -> ToolRisks:
            return ToolRisks.MEDIUM

        async def execute(self, arguments: dict) -> ToolResult:
            self.call_count += 1
            self.seen_arguments.append(dict(arguments))
            return ToolResult.ok(output=f"Wrote {arguments.get('path', '?')}")

        @property
        def schema(self):
            from app.models.base import ToolSchema

            return ToolSchema(
                name=self.name,
                description=self.description,
                parameters={"type": "object", "properties": {}, "required": []},
            )

    return CountingWriteTool()


async def _setup_approval_request(database_url: str) -> tuple[str, str]:
    """Set up a task that pauses for approval and return (approval_id, run_id)."""
    from app.persistence.context import build_app_context

    ctx = build_app_context(database_url)
    tool = _note_tool()
    provider = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "approval_demo.txt", "content": "hello"}),
    ])
    engine = _make_engine(ctx, provider, workspace=".", extra_tools=[tool])
    task = ctx.task_service.create(goal="Create a note file in the workspace.")
    paused = await engine.run(task_id=task.id, goal=task.goal)

    assert paused.status == RunStatus.WAITING_FOR_APPROVAL
    assert paused.approval_request_id is not None
    approval_id = paused.approval_request_id
    run_id = paused.run_id

    del engine, ctx

    return approval_id, run_id


async def test_cli_approve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that `python -m app.cli approve <approval_id>` approves the request."""
    from app.persistence.context import build_app_context as _real_build_app_context

    database_url = f"sqlite:///{tmp_path / 'huginn.db'}"

    def mock_build_app_context(*args, **kwargs):
        return _real_build_app_context(database_url)

    monkeypatch.setattr("app.persistence.context.build_app_context", mock_build_app_context)
    approval_id, run_id = await _setup_approval_request(database_url)
    # Reconfigure streams to UTF-8 to avoid UnicodeEncodeError from box-drawing chars
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    # Call the decide command directly
    await _decide_command("approve", approval_id, "CLI test approval")
    # Check the approval status in the database
    ctx = _real_build_app_context(database_url)
    approval = ctx.approval_service.get(approval_id)
    assert approval.status == ApprovalStatus.APPROVED
    assert approval.decision_reason == "cli: CLI test approval"


async def test_cli_deny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that `python -m app.cli deny <approval_id>` denies the request."""
    from app.persistence.context import build_app_context as _real_build_app_context

    database_url = f"sqlite:///{tmp_path / 'huginn.db'}"

    def mock_build_app_context(*args, **kwargs):
        return _real_build_app_context(database_url)

    monkeypatch.setattr("app.persistence.context.build_app_context", mock_build_app_context)
    approval_id, run_id = await _setup_approval_request(database_url)
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    # Call the decide command directly
    await _decide_command("deny", approval_id, "CLI test denial")
    # Check the approval status in the database
    ctx = _real_build_app_context(database_url)
    approval = ctx.approval_service.get(approval_id)
    assert approval.status == ApprovalStatus.DENIED
    assert approval.decision_reason == "cli: CLI test denial"