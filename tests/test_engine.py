"""Tests for AgentEngine — deterministic multi-step and all failure scenarios.

All tests use MockModelProvider and temporary workspaces.
No live LLM required.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.models.openai_compatible import ProviderError
from app.runtime.engine import AgentEngine
from app.runtime.errors import (
    ActionParsingError,
    AgentRuntimeError,
    MaxStepsExceededError,
    ModelExecutionError,
    ToolExecutionTimeoutError,
)
from app.runtime.limits import RuntimeLimits
from app.runtime.result import RunResult
from app.runs.service import RunService
from app.tasks.models import RunStatus, TaskStatus
from app.tasks.service import TaskService
from app.tools.builtin.list_files import ListFilesTool
from app.tools.builtin.read_file import ReadFileTool
from app.tools.registry import ToolRegistry
from app.tracing.tracer import InMemoryTracer
from tests.fakes import MockModelProvider, SlowTool, make_finish_response, make_tool_response


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Workspace matching the demo scenario (three numbered-record files)."""
    (tmp_path / "alpha.txt").write_text("The project generated 42 records.\n", encoding="utf-8")
    (tmp_path / "beta.txt").write_text("The experiment generated 187 records.\n", encoding="utf-8")
    (tmp_path / "gamma.txt").write_text("The final run generated 93 records.\n", encoding="utf-8")
    return tmp_path


def _make_registry(workspace: Path) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace_path=workspace))
    registry.register(ListFilesTool(workspace_path=workspace))
    return registry


def _make_engine(
    provider: MockModelProvider,
    registry: ToolRegistry,
    limits: RuntimeLimits | None = None,
) -> tuple[AgentEngine, TaskService, RunService, InMemoryTracer]:
    import asyncio
    from app.tools.executor import ToolExecutor

    ts = TaskService()
    rs = RunService()
    tracer = InMemoryTracer()
    _limits = limits or RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5)
    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=_limits.tool_timeout_seconds,
        sleep_fn=lambda _: asyncio.sleep(0),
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
# 1. Core happy path — deterministic 5-step demo scenario
# ---------------------------------------------------------------------------


async def test_full_five_step_demo(workspace: Path) -> None:
    """STEP 1 list_files → STEP 2-4 read each file → STEP 5 FINISH."""
    registry = _make_registry(workspace)

    provider = MockModelProvider([
        make_tool_response("list_files"),
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_tool_response("read_file", {"path": "beta.txt"}),
        make_tool_response("read_file", {"path": "gamma.txt"}),
        make_finish_response("The largest value is 187 in beta.txt."),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="Inspect files and find the largest number.")

    result = await engine.run(task_id=task.id, goal=task.goal)

    # Result
    assert result.status == RunStatus.COMPLETED
    assert result.result == "The largest value is 187 in beta.txt."
    assert result.steps_executed == 5
    assert result.error is None

    # Task lifecycle
    assert ts.get(task.id).status == TaskStatus.COMPLETED

    # Run lifecycle
    runs = rs.list_runs_for_task(task.id)
    assert len(runs) == 1
    run = runs[0]
    assert run.status == RunStatus.COMPLETED
    assert run.started_at is not None
    assert run.finished_at is not None

    # Steps
    steps = rs.get_steps(run.id)
    assert len(steps) == 5
    assert [s.step_number for s in steps] == [1, 2, 3, 4, 5]

    # Traces
    traces = tracer.get_by_run(run.id)
    assert len(traces) == 5

    # Step 1: list_files
    t1 = traces[0]
    assert t1.tool_name == "list_files"
    assert t1.tool_result is not None
    assert "alpha.txt" in t1.tool_result

    # Steps 2–4: read_file
    assert traces[1].tool_name == "read_file"
    assert traces[2].tool_name == "read_file"
    assert traces[3].tool_name == "read_file"

    # Step 5: FINISH
    t5 = traces[4]
    assert t5.tool_name is None
    assert t5.parsed_action is not None
    assert t5.parsed_action["type"] == "finish"


async def test_observations_appended_to_context(workspace: Path) -> None:
    """Each tool observation must appear in the messages of subsequent calls."""
    registry = _make_registry(workspace)

    provider = MockModelProvider([
        make_tool_response("list_files"),
        make_finish_response("done"),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="List the files.")
    await engine.run(task_id=task.id, goal=task.goal)

    # Second call should have seen the observation from list_files
    assert len(provider.calls) == 2
    second_call_messages = provider.calls[1]["messages"]
    # Find the observation message (role=user, content starts with Observation)
    obs_messages = [
        m for m in second_call_messages
        if m["role"] == "user" and m["content"].startswith("Observation:")
    ]
    assert len(obs_messages) == 1
    assert "list_files" in obs_messages[0]["content"]


async def test_step_numbers_are_scoped_to_run(workspace: Path) -> None:
    registry = _make_registry(workspace)
    provider = MockModelProvider([
        make_tool_response("list_files"),
        make_finish_response("done"),
    ])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    run = rs.get_run(result.run_id)
    steps = rs.get_steps(run.id)
    assert steps[0].step_number == 1
    assert steps[1].step_number == 2


async def test_traces_match_step_count(workspace: Path) -> None:
    registry = _make_registry(workspace)
    provider = MockModelProvider([
        make_tool_response("list_files"),
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_finish_response("42"),
    ])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="y")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.steps_executed == 3
    traces = tracer.get_by_run(result.run_id)
    assert len(traces) == 3
    assert [t.step_number for t in traces] == [1, 2, 3]


async def test_trace_contains_model_input_and_output(workspace: Path) -> None:
    registry = _make_registry(workspace)
    provider = MockModelProvider([make_finish_response("quick finish")])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="quick")
    result = await engine.run(task_id=task.id, goal=task.goal)

    trace = tracer.get_by_run(result.run_id)[0]
    assert trace.model_input is not None
    assert len(trace.model_input) >= 2  # system + user goal
    assert trace.model_output is not None
    assert "finish" in trace.model_output


async def test_trace_latency_is_populated(workspace: Path) -> None:
    registry = _make_registry(workspace)
    provider = MockModelProvider([make_finish_response("done")])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="z")
    result = await engine.run(task_id=task.id, goal=task.goal)

    trace = tracer.get_by_run(result.run_id)[0]
    assert trace.latency_ms is not None
    assert trace.latency_ms >= 0


# ---------------------------------------------------------------------------
# 2. Tool failure is observed and loop continues
# ---------------------------------------------------------------------------


async def test_tool_failure_becomes_observation_and_loop_continues(workspace: Path) -> None:
    """read_file on a missing file should produce an observation, not crash."""
    registry = _make_registry(workspace)

    provider = MockModelProvider([
        make_tool_response("read_file", {"path": "missing.txt"}),
        make_finish_response("File was not found, cannot determine the answer."),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="Read missing file.")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    assert result.steps_executed == 2

    # The first trace should record the tool error
    traces = tracer.get_by_run(result.run_id)
    assert traces[0].tool_error is not None
    assert "not found" in traces[0].tool_error.lower()


# ---------------------------------------------------------------------------
# 3. Unknown tool — controlled observation, loop continues
# ---------------------------------------------------------------------------


async def test_unknown_tool_produces_observation_not_crash(workspace: Path) -> None:
    registry = _make_registry(workspace)

    provider = MockModelProvider([
        make_tool_response("delete_the_internet"),
        make_finish_response("Could not perform requested operation."),
    ])

    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="Do something impossible.")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    traces = tracer.get_by_run(result.run_id)
    assert traces[0].tool_error is not None
    assert "unknown tool" in traces[0].tool_error.lower()


# ---------------------------------------------------------------------------
# 4. Malformed model output
# ---------------------------------------------------------------------------


async def test_malformed_json_fails_run() -> None:
    registry = ToolRegistry()
    provider = MockModelProvider(["this is not json at all"])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.FAILED
    assert ts.get(task.id).status == TaskStatus.FAILED
    assert result.error is not None


async def test_invalid_action_type_fails_run() -> None:
    registry = ToolRegistry()
    provider = MockModelProvider(['{"type": "plan", "details": "do stuff"}'])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.FAILED
    assert result.error is not None


async def test_malformed_action_trace_captures_model_output() -> None:
    """Even on parse failure the trace should record the raw model output."""
    registry = ToolRegistry()
    bad_output = "NOT VALID JSON {{{{"
    provider = MockModelProvider([bad_output])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.FAILED
    traces = tracer.get_by_run(result.run_id)
    assert len(traces) == 1
    assert traces[0].model_output == bad_output


async def test_empty_model_output_fails_run() -> None:
    registry = ToolRegistry()
    provider = MockModelProvider([""])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status == RunStatus.FAILED


# ---------------------------------------------------------------------------
# 5. Max steps
# ---------------------------------------------------------------------------


async def test_max_steps_terminates_run() -> None:
    """Provider that never finishes must be stopped by max_steps."""
    limits = RuntimeLimits(max_steps=3, model_timeout_seconds=5, tool_timeout_seconds=5)
    registry = ToolRegistry()
    # Return a finish action but provider is set to keep returning tool actions (registry has no tools)
    # Use unknown tool so loop continues without crashing
    provider = MockModelProvider(
        [make_tool_response("nonexistent")] * 10  # more than max_steps
    )
    engine, ts, rs, tracer = _make_engine(provider, registry, limits=limits)
    task = ts.create(goal="keep going forever")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.FAILED
    assert ts.get(task.id).status == TaskStatus.FAILED
    assert "maximum" in result.error.lower() or "step" in result.error.lower()
    assert result.steps_executed == 3


# ---------------------------------------------------------------------------
# 6. Provider error
# ---------------------------------------------------------------------------


async def test_provider_error_fails_run() -> None:
    registry = ToolRegistry()
    provider = MockModelProvider([ProviderError("model is down", status_code=503)])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.FAILED
    assert ts.get(task.id).status == TaskStatus.FAILED
    assert result.error is not None
    assert "model" in result.error.lower() or "provider" in result.error.lower()


# ---------------------------------------------------------------------------
# 7. Model timeout
# ---------------------------------------------------------------------------


async def test_model_timeout_fails_run() -> None:
    """Provider raises asyncio.TimeoutError — engine should handle it."""
    limits = RuntimeLimits(max_steps=5, model_timeout_seconds=1, tool_timeout_seconds=5)
    registry = ToolRegistry()

    # Simulate a provider that hangs
    async def slow_generate(messages, tools=None):
        await asyncio.sleep(10)
        from app.models.base import ModelResponse
        return ModelResponse(content="late")

    class HangingProvider:
        async def generate(self, messages, tools):
            await asyncio.sleep(10)
            from app.models.base import ModelResponse
            return ModelResponse(content="late")

    engine, ts, rs, tracer = _make_engine(
        HangingProvider(), registry, limits=limits  # type: ignore[arg-type]
    )
    task = ts.create(goal="x")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.FAILED
    assert ts.get(task.id).status == TaskStatus.FAILED
    assert result.error is not None


# ---------------------------------------------------------------------------
# 8. Tool timeout
# ---------------------------------------------------------------------------


async def test_tool_timeout_fails_run() -> None:
    limits = RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=1)
    registry = ToolRegistry()
    registry.register(SlowTool(sleep_seconds=10))  # will exceed 1s timeout

    provider = MockModelProvider([make_tool_response("slow_tool")])
    engine, ts, rs, tracer = _make_engine(provider, registry, limits=limits)
    task = ts.create(goal="run slow tool")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.FAILED
    assert ts.get(task.id).status == TaskStatus.FAILED
    assert result.error is not None


# ---------------------------------------------------------------------------
# 9. State consistency checks
# ---------------------------------------------------------------------------


async def test_successful_run_leaves_consistent_state(workspace: Path) -> None:
    registry = _make_registry(workspace)
    provider = MockModelProvider([make_finish_response("done")])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="simple")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    assert ts.get(task.id).status == TaskStatus.COMPLETED
    run = rs.get_run(result.run_id)
    assert run.status == RunStatus.COMPLETED


async def test_failed_run_leaves_consistent_state() -> None:
    registry = ToolRegistry()
    provider = MockModelProvider(["bad json"])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="fail")
    result = await engine.run(task_id=task.id, goal=task.goal)

    # Both task AND run must be FAILED — never a mismatch
    assert result.status == RunStatus.FAILED
    assert ts.get(task.id).status == TaskStatus.FAILED
    run = rs.get_run(result.run_id)
    assert run.status == RunStatus.FAILED


async def test_run_has_started_at_and_finished_at_on_completion(workspace: Path) -> None:
    registry = _make_registry(workspace)
    provider = MockModelProvider([make_finish_response("done")])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="t")
    result = await engine.run(task_id=task.id, goal=task.goal)

    run = rs.get_run(result.run_id)
    assert run.started_at is not None
    assert run.finished_at is not None
    assert run.finished_at >= run.started_at


async def test_run_has_started_at_and_finished_at_on_failure() -> None:
    registry = ToolRegistry()
    provider = MockModelProvider(["bad"])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="t")
    result = await engine.run(task_id=task.id, goal=task.goal)

    run = rs.get_run(result.run_id)
    assert run.started_at is not None
    assert run.finished_at is not None


# ---------------------------------------------------------------------------
# 10. Markdown-fenced JSON stripping
# ---------------------------------------------------------------------------


async def test_markdown_fenced_json_is_parsed(workspace: Path) -> None:
    """Engine must handle model output wrapped in ```json ... ``` fences."""
    registry = _make_registry(workspace)
    fenced = '```json\n{"type":"finish","result":"fenced answer"}\n```'
    provider = MockModelProvider([fenced])
    engine, ts, rs, tracer = _make_engine(provider, registry)
    task = ts.create(goal="test fences")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    assert result.result == "fenced answer"
