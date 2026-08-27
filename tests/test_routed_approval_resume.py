"""Focused regression test for routed-provider pin restoration after approve/deny.

Bug: `_decide()` (the shared approve/deny path) never called `_maybe_route()`
before `_execute_loop()`, so the `RoutedModelProvider` had no pin for the
existing Run and `generate()` raised:

    RoutingConfigurationError:
    RoutedModelProvider.generate() called before begin_run() for this Run

Fix: `_decide()` now calls `_maybe_route()` before the next model call,
restoring the pinned provider from the persisted Run's routing decision
(never rerouting, never choosing a new provider).
"""

from __future__ import annotations

import pytest

from app.approvals.models import ApprovalStatus
from app.persistence.context import build_app_context
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.tasks.models import RunStatus
from app.tools.base import BaseTool, ToolResult, ToolRisks
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from tests.fakes import MockModelProvider, make_tool_response, make_finish_response


class CountingWriteTool(BaseTool):
    """Tool that requires approval and records execution."""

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


def _make_engine(ctx, provider, workspace: Path | None, extra_tools: list[BaseTool]) -> AgentEngine:
    limits = RuntimeLimits(max_steps=10, model_timeout_seconds=5, tool_timeout_seconds=5)
    registry = ToolRegistry()
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool

    registry.register(CalculatorTool())
    registry.register(ReadFileTool(workspace_path=workspace))
    registry.register(ListFilesTool(workspace_path=workspace))
    for tool in extra_tools:
        registry.register(tool)
    executor = ToolExecutor(registry=registry, default_timeout_seconds=limits.tool_timeout_seconds)
    return AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        memory_provider=ctx.memory_provider,
        memory_service=ctx.memory_service,
        approval_service=ctx.approval_service,
        limits=limits,
    )


def _build_routed_provider():
    """Build a real RoutedModelProvider with a MockModelProvider registered."""
    from app.routing.provider import RoutedModelProvider
    from app.routing.registry import ModelProviderRegistry
    from app.routing.policies import StaticRouter
    from app.routing.models import ModelProviderConfig

    registry = ModelProviderRegistry()
    mock_provider = MockModelProvider([])
    config = ModelProviderConfig(name="mock-provider", is_default=True)
    registry.register(config, mock_provider)
    router = StaticRouter()
    return RoutedModelProvider(
        registry=registry,
        router=router,
        telemetry_service=None,
        policy_name="static",
    )


async def test_routed_provider_pinned_after_approve(tmp_path: Path) -> None:
    """A routed Run that pauses for approval must restore its pinned provider
    on approve, then continue and complete without RoutingConfigurationError.
    """
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = CountingWriteTool()

    routed = _build_routed_provider()
    routed._registry.get("mock-provider")._queue = __import__("collections").deque([
        make_tool_response("write_workspace_note", {"path": "approval_demo.txt", "content": "hello"}),
        make_finish_response("note written"),
    ])

    engine1 = _make_engine(ctx, routed, tmp_path, [tool])
    task = ctx.task_service.create(goal="Use the approval tool.")
    paused = await engine1.run(task_id=task.id, goal=task.goal)

    assert paused.status == RunStatus.WAITING_FOR_APPROVAL
    assert paused.approval_request_id is not None
    approval_id = paused.approval_request_id
    run_id = paused.run_id

    # The Run must have its routing decision persisted by begin_run().
    run = ctx.run_service.get_run(run_id)
    assert run.selected_provider == "mock-provider"
    assert run.routing_policy == "static"

    # Engine 2: approve the request. This is where the bug used to raise.
    engine2 = _make_engine(ctx, routed, tmp_path, [tool])

    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    result = await engine2.approve(approval_id, decided_by="cli", reason="looks safe")

    assert result.status == RunStatus.COMPLETED
    assert result.run_id == run_id
    assert tool.call_count == 1
    assert tool.seen_arguments[0] == {"path": "approval_demo.txt", "content": "hello"}

    # No RoutingConfigurationError occurred — the pinned provider was restored.
    approval = ctx.approval_service.get(approval_id)
    assert approval.status == ApprovalStatus.APPROVED
    assert approval.decision_reason == "cli: looks safe"

    # The pinned provider must NOT have been rerouted: the Run's routing
    # decision is unchanged.
    run_after = ctx.run_service.get_run(run_id)
    assert run_after.selected_provider == "mock-provider"
    assert run_after.routing_policy == "static"


async def test_routed_provider_pinned_after_deny(tmp_path: Path) -> None:
    """A routed Run that pauses for approval must restore its pinned provider
    on deny, then continue and complete without RoutingConfigurationError.
    """
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = CountingWriteTool()

    routed = _build_routed_provider()
    routed._registry.get("mock-provider")._queue = __import__("collections").deque([
        make_tool_response("write_workspace_note", {"path": "denied.txt", "content": "x"}),
        make_finish_response("refused to write"),
    ])

    engine1 = _make_engine(ctx, routed, tmp_path, [tool])
    task = ctx.task_service.create(goal="Use the approval tool.")
    paused = await engine1.run(task_id=task.id, goal=task.goal)

    assert paused.status == RunStatus.WAITING_FOR_APPROVAL
    approval_id = paused.approval_request_id
    run_id = paused.run_id

    run = ctx.run_service.get_run(run_id)
    assert run.selected_provider == "mock-provider"

    engine2 = _make_engine(ctx, routed, tmp_path, [tool])

    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    result = await engine2.deny(approval_id, decided_by="cli", reason="not today")

    assert result.status == RunStatus.COMPLETED
    assert result.run_id == run_id
    assert tool.call_count == 0
    assert not (tmp_path / "denied.txt").exists()

    approval = ctx.approval_service.get(approval_id)
    assert approval.status == ApprovalStatus.DENIED
    assert approval.decision_reason == "cli: not today"

    run_after = ctx.run_service.get_run(run_id)
    assert run_after.selected_provider == "mock-provider"