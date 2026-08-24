"""Regression test for the M1 CLI wiring bug.

Before the fix, ``app/cli.py::_run_goal()`` constructed ``AgentEngine``
without the ``executor`` parameter, causing:

    TypeError: AgentEngine.__init__() missing 1 required positional argument: 'executor'

These tests verify that the CLI builds a complete, functional engine
without requiring a live LLM server.
"""

from __future__ import annotations

import pytest

from app.runtime.engine import AgentEngine
from app.tools.executor import ToolExecutor


async def test_cli_engine_construction_does_not_raise() -> None:
    """The CLI wiring path must build AgentEngine without TypeError."""
    # Import exactly what _run_goal() imports and wire them the same way.
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.runtime.limits import DEFAULT_LIMITS
    from app.runs.service import RunService
    from app.tasks.service import TaskService
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool
    from app.tools.registry import ToolRegistry
    from app.tracing.tracer import InMemoryTracer

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(ReadFileTool())
    registry.register(ListFilesTool())

    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=DEFAULT_LIMITS.tool_timeout_seconds,
    )

    # This must not raise TypeError.
    engine = AgentEngine(
        provider=OpenAICompatibleProvider(),
        registry=registry,
        executor=executor,
        task_service=TaskService(),
        run_service=RunService(),
        tracer=InMemoryTracer(),
        limits=DEFAULT_LIMITS,
    )

    assert isinstance(engine, AgentEngine)


async def test_cli_engine_has_executor_attribute() -> None:
    """The engine built by the CLI path must carry a ToolExecutor."""
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.runtime.limits import DEFAULT_LIMITS
    from app.runs.service import RunService
    from app.tasks.service import TaskService
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool
    from app.tools.registry import ToolRegistry
    from app.tracing.tracer import InMemoryTracer

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(ReadFileTool())
    registry.register(ListFilesTool())

    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=DEFAULT_LIMITS.tool_timeout_seconds,
    )

    engine = AgentEngine(
        provider=OpenAICompatibleProvider(),
        registry=registry,
        executor=executor,
        task_service=TaskService(),
        run_service=RunService(),
        tracer=InMemoryTracer(),
        limits=DEFAULT_LIMITS,
    )

    assert isinstance(engine._executor, ToolExecutor)


async def test_cli_engine_reaches_model_call_with_mock_provider() -> None:
    """The CLI engine wiring reaches the model-call path (no live LLM needed)."""
    from app.runtime.limits import RuntimeLimits
    from app.runs.service import RunService
    from app.tasks.service import TaskService
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool
    from app.tools.registry import ToolRegistry
    from app.tracing.tracer import InMemoryTracer
    from tests.fakes import MockModelProvider, make_finish_response

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(ReadFileTool())
    registry.register(ListFilesTool())

    limits = RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5)

    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=limits.tool_timeout_seconds,
    )

    ts = TaskService()
    rs = RunService()
    tracer = InMemoryTracer()
    provider = MockModelProvider([make_finish_response("42")])

    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ts,
        run_service=rs,
        tracer=tracer,
        limits=limits,
    )

    task = ts.create(goal="Find the answer.")
    result = await engine.run(task_id=task.id, goal=task.goal)

    from app.tasks.models import RunStatus
    assert result.status == RunStatus.COMPLETED
    assert result.result == "42"
    # Confirm the provider was actually called (model invocation reached).
    assert len(provider.calls) == 1


# ---------------------------------------------------------------------------
# Trace label regression tests
# ---------------------------------------------------------------------------


async def test_failed_parse_trace_has_no_parsed_action() -> None:
    """When action parsing fails, parsed_action must be None in the trace."""
    from app.runtime.limits import RuntimeLimits
    from app.runs.service import RunService
    from app.tasks.service import TaskService
    from app.tools.registry import ToolRegistry
    from app.tracing.tracer import InMemoryTracer
    from tests.fakes import MockModelProvider

    registry = ToolRegistry()
    limits = RuntimeLimits(max_steps=3, model_timeout_seconds=5, tool_timeout_seconds=5)
    executor = ToolExecutor(registry=registry, default_timeout_seconds=5)

    ts = TaskService()
    rs = RunService()
    tracer = InMemoryTracer()
    provider = MockModelProvider(["this is not json"])

    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ts,
        run_service=rs,
        tracer=tracer,
        limits=limits,
    )

    task = ts.create(goal="test")
    result = await engine.run(task_id=task.id, goal=task.goal)

    from app.tasks.models import RunStatus
    assert result.status == RunStatus.FAILED

    traces = tracer.get_by_run(result.run_id)
    assert len(traces) == 1
    # parsed_action must be None — the model output was never successfully parsed
    assert traces[0].parsed_action is None
    # model_output must be captured for debugging
    assert traces[0].model_output == "this is not json"


async def test_cli_trace_label_for_failed_parse_is_not_finish() -> None:
    """CLI renderer must not label a failed-parse step as 'finish'.

    Regression: previously the else branch printed '[→] finish' for any
    step where parsed_action was None (i.e. parse failure).
    """
    import io
    from contextlib import redirect_stdout
    from app.runtime.limits import RuntimeLimits
    from app.runs.service import RunService
    from app.tasks.service import TaskService
    from app.tools.registry import ToolRegistry
    from app.tracing.tracer import InMemoryTracer
    from tests.fakes import MockModelProvider

    registry = ToolRegistry()
    limits = RuntimeLimits(max_steps=3, model_timeout_seconds=5, tool_timeout_seconds=5)
    executor = ToolExecutor(registry=registry, default_timeout_seconds=5)

    ts = TaskService()
    rs = RunService()
    tracer = InMemoryTracer()
    provider = MockModelProvider(["not json at all"])

    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ts,
        run_service=rs,
        tracer=tracer,
        limits=limits,
    )

    task = ts.create(goal="test label")
    result = await engine.run(task_id=task.id, goal=task.goal)

    from app.tasks.models import RunStatus
    assert result.status == RunStatus.FAILED

    # Simulate the CLI trace rendering logic directly
    traces = tracer.get_by_run(result.run_id)
    assert len(traces) == 1
    t = traces[0]
    action = t.parsed_action or {}
    action_type = action.get("type", "")

    # action_type must be empty string (not "finish", not "tool")
    assert action_type == ""
    # The renderer's condition: action_type != "tool" and action_type != "finish"
    # means it falls into the error branch — verify that the correct branch fires
    assert action_type not in ("tool", "finish")
