"""M2 core test: durable state survives a simulated process restart.

Phase 1 — an agent run is interrupted after 3 steps (simulated via the
dev-only ``stop_after_steps`` hook, which raises ``KeyboardInterrupt`` so the
Task/Run stay RUNNING).  The database is then discarded and reopened from the
same SQLite file in a brand-new process (new services / repositories).

Phase 2 — ``engine.resume(run_id)`` reconstructs the prior model context and
continues the SAME run to completion.

This is the canonical M2 proof: same task_id, same run_id, 5 continuous
steps, no automatic replay of completed tools.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.persistence.context import build_app_context
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.runtime.wiring import build_standard_registry
from app.tasks.models import RunStatus, TaskStatus
from app.tools.executor import ToolExecutor
from tests.fakes import (
    MockModelProvider,
    make_finish_response,
    make_tool_response,
)


GOAL = "Inspect the files in the workspace and find which contains the largest number."


def _make_workspace(tmp_path: Path) -> Path:
    (tmp_path / "alpha.txt").write_text("The project generated 42 records.\n", encoding="utf-8")
    (tmp_path / "beta.txt").write_text("The experiment generated 187 records.\n", encoding="utf-8")
    (tmp_path / "gamma.txt").write_text("The final run generated 93 records.\n", encoding="utf-8")
    return tmp_path


def _make_engine(ctx, provider, workspace: Path, limits: RuntimeLimits) -> AgentEngine:
    registry = build_standard_registry(workspace_path=workspace)
    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=limits.tool_timeout_seconds,
    )
    return AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        memory_provider=ctx.memory_provider,
        memory_service=ctx.memory_service,
        limits=limits,
    )


async def test_restart_then_resume_completes_same_run(tmp_path: Path) -> None:
    db_path = tmp_path / "huginn.db"
    url = f"sqlite:///{db_path}"

    workspace = _make_workspace(tmp_path)
    base_limits = RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5)

    # ---- Phase 1: execute 3 steps, then simulate a process crash ----
    ctx1 = build_app_context(url)
    provider1 = MockModelProvider([
        make_tool_response("list_files"),
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_tool_response("read_file", {"path": "beta.txt"}),
    ])
    engine1 = _make_engine(
        ctx1, provider1, workspace,
        RuntimeLimits(
            max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5,
            stop_after_steps=3,
        ),
    )
    task = ctx1.task_service.create(goal=GOAL)
    with pytest.raises(KeyboardInterrupt):
        await engine1.run(task_id=task.id, goal=task.goal)

    run = ctx1.run_service.list_runs_for_task(task.id)[0]
    run_id = run.id

    # After interruption the run must be left RUNNING (not FAILED).
    assert ctx1.task_service.get(task.id).status == TaskStatus.RUNNING
    assert ctx1.run_service.get_run(run_id).status == RunStatus.RUNNING

    steps = ctx1.run_service.get_steps(run_id)
    assert len(steps) == 3
    assert [s.step_number for s in steps] == [1, 2, 3]

    traces = ctx1.tracer.get_by_run(run_id)
    assert len(traces) == 3
    assert [t.step_number for t in traces] == [1, 2, 3]

    # Discard all Phase-1 instances entirely.
    del ctx1, engine1, provider1, run

    # ---- Phase 2: brand-new process, same SQLite file ----
    ctx2 = build_app_context(url)
    provider2 = MockModelProvider([
        make_tool_response("read_file", {"path": "gamma.txt"}),
        make_finish_response("beta.txt → 187"),
    ])
    engine2 = _make_engine(ctx2, provider2, workspace, base_limits)

    result = await engine2.resume(run_id)

    # Resume must NOT replay completed tools — the model is only consulted
    # for the two NEW steps (read gamma + finish), not for steps 1-3.
    assert len(provider2.calls) == 2

    # Same Task / Run identity.
    assert result.task_id == task.id
    assert result.run_id == run_id

    assert result.status == RunStatus.COMPLETED
    assert result.result == "beta.txt → 187"

    final_runs = ctx2.run_service.list_runs_for_task(task.id)
    assert len(final_runs) == 1
    assert final_runs[0].status == RunStatus.COMPLETED
    assert ctx2.task_service.get(task.id).status == TaskStatus.COMPLETED

    all_steps = ctx2.run_service.get_steps(run_id)
    assert len(all_steps) == 5
    assert [s.step_number for s in all_steps] == [1, 2, 3, 4, 5]
    # No duplicates.
    assert len({s.step_number for s in all_steps}) == 5

    all_traces = ctx2.tracer.get_by_run(run_id)
    assert len(all_traces) == 5
    assert [t.step_number for t in all_traces] == [1, 2, 3, 4, 5]


async def test_resume_reconstructs_prior_context(tmp_path: Path) -> None:
    """The resumed model must see previous actions and observations."""
    db_path = tmp_path / "huginn.db"
    url = f"sqlite:///{db_path}"
    workspace = _make_workspace(tmp_path)

    # Phase 1: three tool steps, then interrupt.
    ctx1 = build_app_context(url)
    provider1 = MockModelProvider([
        make_tool_response("list_files"),
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_tool_response("read_file", {"path": "beta.txt"}),
    ])
    engine1 = _make_engine(
        ctx1, provider1, workspace,
        RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5,
                      stop_after_steps=3),
    )
    task = ctx1.task_service.create(goal=GOAL)
    with pytest.raises(KeyboardInterrupt):
        await engine1.run(task_id=task.id, goal=task.goal)
    run_id = ctx1.run_service.list_runs_for_task(task.id)[0].id
    del ctx1, engine1, provider1

    # Phase 2: resume and inspect the model's first call.
    ctx2 = build_app_context(url)
    provider2 = MockModelProvider([
        make_tool_response("read_file", {"path": "gamma.txt"}),
        make_finish_response("beta.txt → 187"),
    ])
    engine2 = _make_engine(
        ctx2, provider2, workspace,
        RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    await engine2.resume(run_id)

    assert len(provider2.calls) >= 1
    first_messages = provider2.calls[0]["messages"]
    roles = [m["role"] for m in first_messages]
    contents = "\n".join(m["content"] for m in first_messages)

    # The reconstructed history must include prior tool observations.
    assert "list_files" in contents
    assert "42" in contents           # alpha.txt result
    assert "187" in contents          # beta.txt result
    # Exactly one system + one goal message at the head.
    assert roles.count("system") == 1
    assert any(m["role"] == "user" and m["content"].startswith("Goal:") for m in first_messages)


async def test_completed_run_cannot_be_resumed(tmp_path: Path) -> None:
    db_path = tmp_path / "huginn.db"
    url = f"sqlite:///{db_path}"
    workspace = _make_workspace(tmp_path)

    ctx = build_app_context(url)
    provider = MockModelProvider([make_finish_response("done")])
    engine = _make_engine(
        ctx, provider, workspace,
        RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal=GOAL)
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status == RunStatus.COMPLETED

    from app.runtime.errors import ResumeNotAllowedError

    with pytest.raises(ResumeNotAllowedError):
        await engine.resume(result.run_id)


async def test_failed_run_cannot_be_auto_resumed(tmp_path: Path) -> None:
    db_path = tmp_path / "huginn.db"
    url = f"sqlite:///{db_path}"
    workspace = _make_workspace(tmp_path)

    ctx = build_app_context(url)
    provider = MockModelProvider(["not valid json"])
    engine = _make_engine(
        ctx, provider, workspace,
        RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal=GOAL)
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status == RunStatus.FAILED

    from app.runtime.errors import ResumeNotAllowedError

    with pytest.raises(ResumeNotAllowedError):
        await engine.resume(result.run_id)
