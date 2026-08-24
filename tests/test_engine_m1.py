"""M1 engine integration tests.

Proves that:
- Retry succeeds inside a real agent run (FlakyTool + policy)
- Retry exhaustion becomes an observation (loop continues)
- Invalid arguments produce INVALID_ARGUMENTS observation, loop continues
- Unknown tool produces UNKNOWN_TOOL observation, loop continues
- Traces contain M1 fields (error_code, attempt_count, total_latency_ms)
- State consistency is preserved in all these scenarios
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.runs.service import RunService
from app.tasks.models import RunStatus, TaskStatus
from app.tasks.service import TaskService
from app.tools.errors import ToolErrorCode
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tools.retry import RetryPolicy
from app.tracing.tracer import InMemoryTracer
from tests.fakes import (
    AlwaysFailingTool,
    FlakyTool,
    MockModelProvider,
    make_finish_response,
    make_tool_response,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_engine(
    provider,
    registry: ToolRegistry,
    limits: RuntimeLimits | None = None,
    sleep_fn=None,
):
    import asyncio

    ts = TaskService()
    rs = RunService()
    tracer = InMemoryTracer()
    limits = limits or RuntimeLimits(max_steps=10, model_timeout_seconds=5, tool_timeout_seconds=5)
    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=limits.tool_timeout_seconds,
        sleep_fn=sleep_fn or (lambda _: asyncio.sleep(0)),
    )
    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ts,
        run_service=rs,
        tracer=tracer,
        limits=limits,
    )
    return engine, ts, rs, tracer


# ---------------------------------------------------------------------------
# 1. Retry succeeds within a real agent run
# ---------------------------------------------------------------------------


async def test_retry_success_in_agent_run() -> None:
    """FlakyTool fails attempt 1, succeeds on attempt 2. Run completes."""

    class FlakyWithPolicy(FlakyTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.0,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    flaky = FlakyWithPolicy(fail_times=1)
    registry = ToolRegistry()
    registry.register(flaky)

    provider = MockModelProvider([
        make_tool_response("flaky_tool"),
        make_finish_response("flaky succeeded"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="run flaky tool")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    assert result.result == "flaky succeeded"
    assert ts.get(task.id).status == TaskStatus.COMPLETED

    # Check trace for attempt_count
    traces = tracer.get_by_run(result.run_id)
    tool_trace = traces[0]
    assert tool_trace.tool_name == "flaky_tool"
    assert tool_trace.tool_attempt_count == 2
    assert tool_trace.tool_error is None  # succeeded


async def test_retry_success_model_receives_success_observation() -> None:
    """After a retried success, the model must see a success observation."""

    class FlakyWithPolicy(FlakyTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.0,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    flaky = FlakyWithPolicy(fail_times=1)
    registry = ToolRegistry()
    registry.register(flaky)

    provider = MockModelProvider([
        make_tool_response("flaky_tool"),
        make_finish_response("done"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    await engine.run(task_id=task.id, goal=task.goal)

    # Second model call should receive a success observation
    second_call_messages = provider.calls[1]["messages"]
    obs = [m for m in second_call_messages if "Observation:" in m["content"]]
    assert len(obs) == 1
    assert '"success": true' in obs[0]["content"]
    assert '"attempt_count": 2' in obs[0]["content"]


# ---------------------------------------------------------------------------
# 2. Retry exhaustion becomes observation — loop continues
# ---------------------------------------------------------------------------


async def test_retry_exhaustion_becomes_observation_loop_continues() -> None:
    """Exhausted retries produce a failure observation; the run does NOT crash."""

    class AlwaysFailingWithPolicy(AlwaysFailingTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.0,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    tool = AlwaysFailingWithPolicy()
    registry = ToolRegistry()
    registry.register(tool)

    provider = MockModelProvider([
        make_tool_response("always_failing_tool"),
        make_finish_response("gave up after tool failure"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="try the always-failing tool")
    result = await engine.run(task_id=task.id, goal=task.goal)

    # Run should COMPLETE — model chose to FINISH after observing the failure.
    assert result.status == RunStatus.COMPLETED
    assert result.steps_executed == 2

    # Trace step 1 should record the failure with attempt_count = 2
    traces = tracer.get_by_run(result.run_id)
    assert traces[0].tool_attempt_count == 2
    assert traces[0].tool_error is not None


# ---------------------------------------------------------------------------
# 3. Invalid arguments — loop continues
# ---------------------------------------------------------------------------


async def test_invalid_arguments_produces_observation_loop_continues() -> None:
    """Model sends wrong argument name; executor returns INVALID_ARGUMENTS."""
    from app.tools.builtin.calculator import CalculatorTool

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    # "expr" is wrong — the field is "expression"
    provider = MockModelProvider([
        make_tool_response("calculator", {"expr": "2+2"}),
        make_finish_response("could not calculate"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="calculate")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    assert result.steps_executed == 2

    traces = tracer.get_by_run(result.run_id)
    assert traces[0].tool_error_code == ToolErrorCode.INVALID_ARGUMENTS.value
    assert traces[0].tool_error is not None

    # Model must have received INVALID_ARGUMENTS observation
    second_call = provider.calls[1]["messages"]
    obs = [m for m in second_call if "Observation:" in m["content"]]
    assert any("INVALID_ARGUMENTS" in m["content"] for m in obs)


async def test_invalid_arguments_tool_not_executed() -> None:
    """With invalid args, the tool.execute() must not be called."""
    from app.tools.builtin.calculator import CalculatorTool

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    # Empty arguments — "expression" is required
    provider = MockModelProvider([
        make_tool_response("calculator", {}),
        make_finish_response("done"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    traces = tracer.get_by_run(result.run_id)
    assert traces[0].tool_error_code == ToolErrorCode.INVALID_ARGUMENTS.value


# ---------------------------------------------------------------------------
# 4. Unknown tool — observation, loop continues
# ---------------------------------------------------------------------------


async def test_unknown_tool_produces_observation_loop_continues_m1() -> None:
    registry = ToolRegistry()  # empty

    provider = MockModelProvider([
        make_tool_response("delete_the_internet"),
        make_finish_response("cannot do that"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    traces = tracer.get_by_run(result.run_id)
    assert traces[0].tool_error_code == ToolErrorCode.UNKNOWN_TOOL.value


# ---------------------------------------------------------------------------
# 5. Trace M1 fields populated correctly
# ---------------------------------------------------------------------------


async def test_trace_has_m1_fields_on_success(tmp_path: Path) -> None:
    from app.tools.builtin.list_files import ListFilesTool

    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    registry = ToolRegistry()
    registry.register(ListFilesTool(workspace_path=tmp_path))

    provider = MockModelProvider([
        make_tool_response("list_files"),
        make_finish_response("done"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="list")
    result = await engine.run(task_id=task.id, goal=task.goal)

    traces = tracer.get_by_run(result.run_id)
    t = traces[0]
    assert t.tool_name == "list_files"
    assert t.tool_attempt_count == 1
    assert t.tool_error_code is None   # success
    assert t.tool_total_latency_ms is not None
    assert t.tool_total_latency_ms >= 0.0


async def test_trace_has_error_code_on_failure() -> None:
    from app.tools.builtin.read_file import ReadFileTool

    registry = ToolRegistry()
    registry.register(ReadFileTool())

    provider = MockModelProvider([
        make_tool_response("read_file", {"path": "nonexistent.txt"}),
        make_finish_response("not found"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="read")
    result = await engine.run(task_id=task.id, goal=task.goal)

    traces = tracer.get_by_run(result.run_id)
    # NOT_FOUND error code from the executor
    assert traces[0].tool_error_code == ToolErrorCode.NOT_FOUND.value


# ---------------------------------------------------------------------------
# 6. State consistency remains intact
# ---------------------------------------------------------------------------


async def test_state_consistent_after_retry_success() -> None:
    class FlakyWithPolicy(FlakyTool):
        @property
        def retry_policy(self):
            return RetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.0,
                retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
            )

    flaky = FlakyWithPolicy(fail_times=1)
    registry = ToolRegistry()
    registry.register(flaky)

    provider = MockModelProvider([
        make_tool_response("flaky_tool"),
        make_finish_response("ok"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    assert ts.get(task.id).status == TaskStatus.COMPLETED
    run = rs.get_run(result.run_id)
    assert run.status == RunStatus.COMPLETED
    assert run.finished_at is not None
