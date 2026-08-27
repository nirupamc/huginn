"""M4 tests — human approval gates.

Coverage map (spec section → test):

    §31  ASK pause                    — test_ask_persists_request_and_pauses_run
    §32  approve continuation         — test_approve_executes_exact_action_and_completes
    §33  human deny continuation      — test_deny_records_denial_and_model_continues
    §34  policy DENY (no pause)       — test_policy_deny_continues_without_pause
    §35  restart + approve            — test_approval_survives_restart_then_approve
    §36  restart + deny               — test_denial_survives_restart
    §37  plain resume cannot bypass   — test_plain_resume_cannot_bypass_approval
    §38  exact persisted arguments    — covered by §32/§35 (exact-args assertions)
    §39  validation after approval    — test_approved_action_still_passes_validation
    §40  sequential approvals         — test_multiple_sequential_approvals
    §24  duplicate decision           — test_duplicate_approve_cannot_execute_twice
    §29  completion event once        — asserted in the approve/restart tests
    §28  memory snapshot untouched    — test_memory_snapshot_not_requeried_after_approval

All tests use MockModelProvider against real SQLite files (restart semantics)
or in-memory services (unit level).  No live model required.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.actions.schemas import ToolAction
from app.approvals.errors import (
    AlreadyDecidedError,
    ApprovalNotFoundError,
    RunNotWaitingForApprovalError,
)
from app.approvals.models import ApprovalPolicyResult, PolicyOutcome, ApprovalStatus
from app.persistence.context import build_app_context
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.runtime.wiring import build_standard_registry
from app.tasks.models import RunStatus, TaskStatus
from app.tools.base import BaseTool, ToolResult, ToolRisks
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from tests.fakes import (
    MockMemoryProvider,
    MockModelProvider,
    make_finish_response,
    make_tool_response,
)

GOAL = "Create a note file in the workspace."


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class CountingWriteTool(BaseTool):
    """Harmless side-effecting tool with an execution counter (test double for
    write_workspace_note)."""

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


def _make_engine(
    ctx,
    provider,
    workspace: Path | None = None,
    limits: RuntimeLimits | None = None,
    registry: ToolRegistry | None = None,
    memory_provider=None,
    extra_tools: list[BaseTool] | None = None,
) -> tuple[AgentEngine, ToolRegistry]:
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
        # approval_service defaults to in-memory; pass ctx's when durable.
        approval_service=getattr(ctx, "approval_service", None),
        limits=limits,
    )
    return engine, registry


def _note_tool() -> CountingWriteTool:
    return CountingWriteTool()


# ---------------------------------------------------------------------------
# §31 — ASK pauses the Run and persists everything
# ---------------------------------------------------------------------------


async def test_ask_persists_request_and_pauses_run(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = _note_tool()
    provider = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "approval_demo.txt", "content": "hello"}),
    ])
    engine, _ = _make_engine(ctx, provider, workspace=tmp_path, extra_tools=[tool])
    task = ctx.task_service.create(goal=GOAL)

    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.WAITING_FOR_APPROVAL
    assert result.approval_request_id is not None

    # Task stays RUNNING while the Run waits on a human.
    assert ctx.task_service.get(task.id).status == TaskStatus.RUNNING
    run = ctx.run_service.get_run(result.run_id)
    assert run.status == RunStatus.WAITING_FOR_APPROVAL

    # Approval request persisted PENDING and bound to the exact action.
    approval = ctx.approval_service.get(result.approval_request_id)
    assert approval.status == ApprovalStatus.PENDING
    assert approval.tool_name == "write_workspace_note"
    assert approval.tool_arguments == {"path": "approval_demo.txt", "content": "hello"}
    assert approval.task_id == task.id
    assert approval.run_id == result.run_id
    assert approval.step_number == 1

    # Step persisted with the model's selection but NO execution result.
    steps = ctx.run_service.get_steps(result.run_id)
    assert len(steps) == 1
    assert steps[0].tool_name == "write_workspace_note"
    assert steps[0].parsed_action["type"] == "tool"
    assert steps[0].observation is None
    assert steps[0].tool_success is None

    # Trace persisted.
    traces = ctx.tracer.get_by_run(result.run_id)
    assert len(traces) == 1
    assert traces[0].model_output is not None

    # Nothing executed.
    assert tool.call_count == 0
    assert not (tmp_path / "approval_demo.txt").exists()

    # No memory completion event emitted while waiting.
    assert len(ctx.memory_service.list_writes(result.run_id)) == 0


# ---------------------------------------------------------------------------
# §32 — approve executes the EXACT action once and completes the same Run
# ---------------------------------------------------------------------------


async def test_approve_executes_exact_action_and_completes(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = _note_tool()
    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "approval_demo.txt", "content": "original"}),
    ])
    engine1, _ = _make_engine(ctx, provider1, workspace=tmp_path, extra_tools=[tool])
    task = ctx.task_service.create(goal=GOAL)
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    run_id = paused.run_id

    # Continue with a NEW engine object (fresh provider) on the same context.
    provider2 = MockModelProvider([make_finish_response("note written")])
    engine2, _ = _make_engine(ctx, provider2, workspace=tmp_path, extra_tools=[tool])

    result = await engine2.approve(paused.approval_request_id, reason="looks safe")

    assert result.status == RunStatus.COMPLETED
    assert result.task_id == task.id
    assert result.run_id == run_id

    approval = ctx.approval_service.get(paused.approval_request_id)
    assert approval.status == ApprovalStatus.APPROVED
    assert approval.decided_at is not None

    assert tool.call_count == 1
    assert tool.seen_arguments[0] == {"path": "approval_demo.txt", "content": "original"}

    # The model continued reasoning on the SAME run and saw the observation.
    assert len(provider2.calls) == 1
    contents = "\n".join(m["content"] for m in provider2.calls[0]["messages"])
    assert "Wrote approval_demo.txt" in contents
    # The approved action was NOT regenerated by the model.
    assistant_msgs = [
        m for m in provider2.calls[0]["messages"]
        if m["role"] == "assistant"
    ]
    assert any("write_workspace_note" in m["content"] for m in assistant_msgs)
    assert not any(
        '"type":"finish"' in m["content"] or '"type": "finish"' in m["content"]
        for m in assistant_msgs[:-1]
    )

    # Step numbering remains valid: step 1 executed, step 2 finished.
    all_steps = ctx.run_service.get_steps(run_id)
    assert [s.step_number for s in all_steps] == [1, 2]
    assert all_steps[0].tool_success is True

    run = ctx.run_service.get_run(run_id)
    assert run.status == RunStatus.COMPLETED
    assert ctx.task_service.get(task.id).status == TaskStatus.COMPLETED


# ---------------------------------------------------------------------------
# §33 — deny records denial; model continues safely
# ---------------------------------------------------------------------------


async def test_deny_records_denial_and_model_continues(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = _note_tool()
    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "denied.txt", "content": "x"}),
    ])
    engine1, _ = _make_engine(ctx, provider1, workspace=tmp_path, extra_tools=[tool])
    task = ctx.task_service.create(goal=GOAL)
    paused = await engine1.run(task_id=task.id, goal=task.goal)

    provider2 = MockModelProvider([make_finish_response("refused to write")])
    engine2, _ = _make_engine(ctx, provider2, workspace=tmp_path, extra_tools=[tool])

    result = await engine2.deny(paused.approval_request_id, reason="not today")

    assert result.status == RunStatus.COMPLETED
    approval = ctx.approval_service.get(paused.approval_request_id)
    assert approval.status == ApprovalStatus.DENIED
    assert approval.decided_at is not None

    assert tool.call_count == 0
    assert not (tmp_path / "denied.txt").exists()

    # Denial observation reached the model.
    contents = "\n".join(m["content"] for m in provider2.calls[0]["messages"])
    assert "Human approval denied" in contents
    assert "APPROVAL_DENIED" in contents

    run = ctx.run_service.get_run(paused.run_id)
    assert run.status == RunStatus.COMPLETED
    assert ctx.task_service.get(task.id).status == TaskStatus.COMPLETED


# ---------------------------------------------------------------------------
# §34 — policy DENY never pauses and never executes
# ---------------------------------------------------------------------------


class DenyAllPolicy:
    kind = "deny_all"

    async def evaluate(self, *, tool_name, arguments, context) -> ApprovalPolicyResult:
        return ApprovalPolicyResult(
            outcome=PolicyOutcome.DENY,
            reason=f"{tool_name} denied by test policy",
            tool_name=tool_name,
            arguments=arguments,
            policy_name=self.kind,
        )


async def test_policy_deny_continues_without_pause(tmp_path: Path) -> None:
    from app.tools.builtin.read_file import ReadFileTool

    ctx = build_app_context(f"sqlite:///{tmp_path / 'huginn.db'}")
    read_tool = ReadFileTool(workspace_path=tmp_path)
    (tmp_path / "alpha.txt").write_text("42", encoding="utf-8")

    provider = MockModelProvider([
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_finish_response("done"),
    ])
    limits = RuntimeLimits(max_steps=10, model_timeout_seconds=5, tool_timeout_seconds=5)
    registry = ToolRegistry()
    registry.register(read_tool)
    executor = ToolExecutor(registry=registry, default_timeout_seconds=5)
    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        approval_policy=DenyAllPolicy(),
        limits=limits,
    )
    task = ctx.task_service.create(goal="read alpha")
    result = await engine.run(task_id=task.id, goal=task.goal)

    # No human pause occurred — the loop continued straight through.
    assert result.status == RunStatus.COMPLETED
    assert result.steps_executed == 2
    approvals = ctx.approval_service.list_by_run(result.run_id)
    assert approvals == []

    # Model received the policy-denial observation and continued.
    second_call = provider.calls[1]["messages"]
    contents = "\n".join(m["content"] for m in second_call)
    assert "Action denied by policy" in contents
    assert "APPROVAL_DENIED" in contents

    trace1 = ctx.tracer.get_by_run(result.run_id)[0]
    assert trace1.tool_error_code == "APPROVAL_DENIED"
    assert trace1.tool_success is False
    assert trace1.tool_result is None


# ---------------------------------------------------------------------------
# §24 — duplicate decisions can never execute twice
# ---------------------------------------------------------------------------


async def test_duplicate_approve_cannot_execute_twice(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = _note_tool()
    provider = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "once.txt", "content": "x"}),
        make_finish_response("first continuation done"),
        make_finish_response("second continuation must never happen"),
    ])
    engine, _ = _make_engine(ctx, provider, workspace=tmp_path, extra_tools=[tool])
    task = ctx.task_service.create(goal=GOAL)
    paused = await engine.run(task_id=task.id, goal=task.goal)

    first = await engine.approve(paused.approval_request_id)
    assert first.status == RunStatus.COMPLETED
    assert tool.call_count == 1

    with pytest.raises(AlreadyDecidedError):
        await engine.approve(paused.approval_request_id)

    # Also denying afterwards is refused.
    with pytest.raises(AlreadyDecidedError):
        await engine.deny(paused.approval_request_id)

    assert tool.call_count == 1
    assert len(tool.seen_arguments) == 1


# ---------------------------------------------------------------------------
# §37 — plain resume cannot bypass WAITING_FOR_APPROVAL
# ---------------------------------------------------------------------------


async def test_plain_resume_cannot_bypass_approval(tmp_path: Path) -> None:
    from app.approvals.errors import ApprovalRequiredError

    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = _note_tool()
    provider = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "blocked.txt", "content": "x"}),
    ])
    engine, _ = _make_engine(ctx, provider, workspace=tmp_path, extra_tools=[tool])
    task = ctx.task_service.create(goal=GOAL)
    paused = await engine.run(task_id=task.id, goal=task.goal)
    assert paused.status == RunStatus.WAITING_FOR_APPROVAL

    calls_before = len(provider.calls)
    with pytest.raises(ApprovalRequiredError) as exc_info:
        await engine.resume(paused.run_id)

    assert exc_info.value.approval_id == paused.approval_request_id
    assert tool.call_count == 0
    assert len(provider.calls) == calls_before  # no model call either
    assert ctx.run_service.get_run(paused.run_id).status == RunStatus.WAITING_FOR_APPROVAL


# ---------------------------------------------------------------------------
# §35/§38 — full restart: new process objects, approve, exact args preserved
# ---------------------------------------------------------------------------


async def test_approval_survives_restart_then_approve(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    memory = MockMemoryProvider(retrieval_items=[])

    # ---- Phase 1: pause on ASK ----
    ctx1 = build_app_context(url)
    tool1 = _note_tool()
    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "durable.txt", "content": "survives"}),
    ])
    engine1, _ = _make_engine(ctx1, provider1, workspace=tmp_path, extra_tools=[tool1],
                              memory_provider=memory)
    task = ctx1.task_service.create(goal=GOAL)
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    assert paused.status == RunStatus.WAITING_FOR_APPROVAL
    del ctx1, engine1, provider1

    # ---- Phase 2: brand-new context/services/engine against same DB ----
    ctx2 = build_app_context(url)
    tool2 = _note_tool()
    memory2 = MockMemoryProvider(retrieval_items=[])
    provider2 = MockModelProvider([make_finish_response("resumed and finished")])
    engine2, _ = _make_engine(ctx2, provider2, workspace=tmp_path, extra_tools=[tool2],
                              memory_provider=memory2)
    result = await engine2.approve(paused.approval_request_id)

    # Same identity everywhere.
    assert result.task_id == task.id
    assert result.run_id == paused.run_id

    approval = ctx2.approval_service.get(paused.approval_request_id)
    assert approval.status == ApprovalStatus.APPROVED
    assert approval.tool_name == "write_workspace_note"
    assert approval.tool_arguments == {"path": "durable.txt", "content": "survives"}

    assert tool2.call_count == 1
    assert tool2.seen_arguments[0] == {"path": "durable.txt", "content": "survives"}
    assert result.status == RunStatus.COMPLETED
    assert ctx2.task_service.get(task.id).status == TaskStatus.COMPLETED

    # Completion event emitted exactly once across the whole lifecycle:
    # Phase 1 never reached FINISH; Phase 2 emitted it once.
    assert len(memory.record_calls) == 0
    assert len(memory2.record_calls) == 1

    # Memory was retrieved exactly once (Phase 1); Phase 2 reused the snapshot.
    assert len(memory.retrieve_calls) == 1


async def test_denial_survives_restart(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"

    ctx1 = build_app_context(url)
    tool1 = _note_tool()
    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "never.txt", "content": "x"}),
    ])
    engine1, _ = _make_engine(ctx1, provider1, workspace=tmp_path, extra_tools=[tool1])
    task = ctx1.task_service.create(goal=GOAL)
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    del ctx1, engine1, provider1

    ctx2 = build_app_context(url)
    tool2 = _note_tool()
    provider2 = MockModelProvider([make_finish_response("accepted refusal")])
    engine2, _ = _make_engine(ctx2, provider2, workspace=tmp_path, extra_tools=[tool2])

    result = await engine2.deny(paused.approval_request_id)

    assert result.task_id == task.id
    assert result.run_id == paused.run_id
    assert tool2.call_count == 0
    assert not (tmp_path / "never.txt").exists()
    assert result.status == RunStatus.COMPLETED
    assert ctx2.approval_service.get(paused.approval_request_id).status == ApprovalStatus.DENIED


# ---------------------------------------------------------------------------
# §39 — approval does NOT bypass executor/tool validation or path safety
# ---------------------------------------------------------------------------


async def test_approved_action_still_passes_validation(tmp_path: Path) -> None:
    from app.tools.builtin.write_workspace_note import WriteWorkspaceNoteTool

    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    secret_outside = tmp_path.parent / ("secret_" + str(abs(hash(tmp_path)))[:6] + ".txt")
    ctx = build_app_context(url)
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    write_tool = WriteWorkspaceNoteTool(workspace_path=ws)

    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "../../secret_escape.txt", "content": "evil"}),
    ])
    engine1, _ = _make_engine(ctx, provider1, workspace=ws, extra_tools=[write_tool])
    task = ctx.task_service.create(goal="escape the workspace")
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    assert paused.status == RunStatus.WAITING_FOR_APPROVAL

    provider2 = MockModelProvider([make_finish_response("acknowledged failure")])
    engine2, _ = _make_engine(ctx, provider2, workspace=ws, extra_tools=[write_tool])
    result = await engine2.approve(paused.approval_request_id)

    # Approval recorded…
    assert ctx.approval_service.get(paused.approval_request_id).status == ApprovalStatus.APPROVED

    # …but security validation still rejected the traversal attempt.
    steps = ctx.run_service.get_steps(paused.run_id)
    assert steps[0].tool_success is False
    assert "traversal" in (steps[0].tool_error or "").lower()
    assert result.status == RunStatus.COMPLETED

    # No external file written anywhere near tmp_path parent.
    assert not list(tmp_path.parent.glob("secret_*.txt"))

    # Model received the failure observation.
    contents = "\n".join(m["content"] for m in provider2.calls[0]["messages"])
    assert "escapes the workspace" in contents


# ---------------------------------------------------------------------------
# §40 — multiple sequential approvals on one Run
# ---------------------------------------------------------------------------


async def test_multiple_sequential_approvals(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = _note_tool()
    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "a.txt", "content": "first"}),
    ])
    engine1, _ = _make_engine(ctx, provider1, workspace=tmp_path, extra_tools=[tool])
    task = ctx.task_service.create(goal=GOAL)
    pause1 = await engine1.run(task_id=task.id, goal=task.goal)

    provider2 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "b.txt", "content": "second"}),
    ])
    engine2, _ = _make_engine(ctx, provider2, workspace=tmp_path, extra_tools=[tool])
    mid = await engine2.approve(pause1.approval_request_id)
    assert mid.status == RunStatus.WAITING_FOR_APPROVAL

    provider3 = MockModelProvider([make_finish_response("both notes written")])
    engine3, _ = _make_engine(ctx, provider3, workspace=tmp_path, extra_tools=[tool])
    final = await engine3.approve(mid.approval_request_id)

    assert final.status == RunStatus.COMPLETED
    assert tool.call_count == 2
    approvals = ctx.approval_service.list_by_run(final.run_id)
    assert [a.status for a in approvals] == [ApprovalStatus.APPROVED, ApprovalStatus.APPROVED]

    steps = ctx.run_service.get_steps(final.run_id)
    assert [s.step_number for s in steps] == [1, 2, 3]
    runs = ctx.run_service.list_runs_for_task(task.id)
    assert runs[0].status == RunStatus.COMPLETED


# ---------------------------------------------------------------------------
# §28 — memory snapshot is reused on approval continuation (no re-query)
# ---------------------------------------------------------------------------


async def test_memory_snapshot_not_requeried_after_approval(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    memory1 = MockMemoryProvider(retrieval_items=[])

    ctx1 = build_app_context(url)
    tool1 = _note_tool()
    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "m.txt", "content": "mem"}),
    ])
    engine1, _ = _make_engine(ctx1, provider1, workspace=tmp_path, extra_tools=[tool1],
                              memory_provider=memory1)
    task = ctx1.task_service.create(goal=GOAL)
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    assert len(memory1.retrieve_calls) == 1
    del ctx1, engine1, provider1, memory1

    ctx2 = build_app_context(url)
    tool2 = _note_tool()
    memory2 = MockMemoryProvider(retrieval_items=[])
    provider2 = MockModelProvider([make_finish_response("done with memory intact")])
    engine2, _ = _make_engine(ctx2, provider2, workspace=tmp_path, extra_tools=[tool2],
                              memory_provider=memory2)
    result = await engine2.approve(paused.approval_request_id)

    assert result.status == RunStatus.COMPLETED
    # Continuation did NOT re-query the memory provider.
    assert len(memory2.retrieve_calls) == 0
    # And emitted the completion event exactly once.
    assert len(memory2.record_calls) == 1


# ---------------------------------------------------------------------------
# Unit-level service/repository behaviour
# ---------------------------------------------------------------------------


async def test_approval_service_rejects_illegal_lifecycle() -> None:
    from app.approvals.service import ApprovalService
    from app.approvals.models import ApprovalRequest

    service = ApprovalService()
    request = service.create(ApprovalRequest(
        task_id="t", run_id="r", step_number=1,
        tool_name="write_workspace_note",
        tool_arguments={"path": "p"},
        reason="policy",
    ))

    pending = service.get_pending_for_run("r")
    assert pending is not None and pending.id == request.id

    decided = service.save_decision(request.id, ApprovalStatus.DENIED, "human", "no")
    assert decided.status == ApprovalStatus.DENIED

    with pytest.raises(AlreadyDecidedError):
        service.save_decision(request.id, ApprovalStatus.APPROVED, "human", "")
    with pytest.raises(AlreadyDecidedError):
        service.save_decision(request.id, ApprovalStatus.DENIED, "human", "")

    assert service.get_pending_for_run("r") is None
    assert service.list_by_run("r")[0].status == ApprovalStatus.DENIED

    with pytest.raises(ApprovalNotFoundError):
        service.get("missing-id")


async def test_unknown_approval_raises_not_found(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    provider = MockModelProvider([])
    engine, _ = _make_engine(ctx, provider, workspace=tmp_path)
    with pytest.raises(ApprovalNotFoundError):
        await engine.approve("no-such-approval")


async def test_approve_on_non_waiting_run_is_refused(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = _note_tool()
    provider = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "x.txt", "content": "x"}),
        make_finish_response("finished without approval?"),
    ])
    engine, _ = _make_engine(ctx, provider, workspace=tmp_path, extra_tools=[tool])
    task = ctx.task_service.create(goal=GOAL)
    paused = await engine.run(task_id=task.id, goal=task.goal)

    # Simulate state drift: someone completed the run out-of-band.
    run = ctx.run_service.get_run(paused.run_id)
    run.complete()
    ctx.run_service.save(run)

    with pytest.raises(RunNotWaitingForApprovalError):
        await engine.approve(paused.approval_request_id)
    assert tool.call_count == 0


async def test_safe_tools_allow_and_write_tool_asks(tmp_path: Path) -> None:
    """Existing safe tools remain ALLOW; only requires_approval tools ASK."""
    from app.approvals.policy import MetadataApprovalPolicy
    from app.approvals.models import ApprovalContext
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool
    from app.tools.builtin.write_workspace_note import WriteWorkspaceNoteTool

    policy = MetadataApprovalPolicy(None)
    ctx_data = {
        "calculator": CalculatorTool(),
        "read_file": ReadFileTool(workspace_path=tmp_path),
        "list_files": ListFilesTool(workspace_path=tmp_path),
        "write_workspace_note": WriteWorkspaceNoteTool(workspace_path=tmp_path),
    }

    class FakeRegistry:
        def get(self, name):
            return ctx_data[name]

    policy._registry = FakeRegistry()
    context = ApprovalContext(task_id="t", run_id="r", step_number=1, goal="g")

    results = {}
    for name, tool in ctx_data.items():
        results[name] = await policy.evaluate(
            tool_name=name, arguments={}, context=context,
        )

    assert results["calculator"].outcome is PolicyOutcome.ALLOW
    assert results["read_file"].outcome is PolicyOutcome.ALLOW
    assert results["list_files"].outcome is PolicyOutcome.ALLOW
    assert results["write_workspace_note"].outcome is PolicyOutcome.ASK


async def test_disabled_approvals_preserve_m3_behaviour(tmp_path: Path) -> None:
    """HUGINN_APPROVALS_ENABLED=false → AllowAllApprovalPolicy, M3 parity."""
    from app.approvals.policy import AllowAllApprovalPolicy

    ctx = build_app_context(f"sqlite:///{tmp_path / 'huginn.db'}")
    tool = _note_tool()
    provider = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "instant.txt", "content": "x"}),
        make_finish_response("wrote instantly"),
    ])
    limits = RuntimeLimits(max_steps=10, model_timeout_seconds=5, tool_timeout_seconds=5)
    registry = ToolRegistry()
    registry.register(tool)
    executor = ToolExecutor(registry=registry, default_timeout_seconds=5)
    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        approval_policy=AllowAllApprovalPolicy(registry),
        limits=limits,
    )
    task = ctx.task_service.create(goal=GOAL)
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    assert tool.call_count == 1
    assert ctx.approval_service.list_by_run(result.run_id) == []
