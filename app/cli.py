"""Minimal CLI entry point for manual Huginn testing.

Usage::

    python -m app.cli run "Inspect the files in the demo workspace and determine which contains the largest number."

This does NOT require a running FastAPI server — it wires the engine
directly and calls it from the command line.

Requires a real OpenAI-compatible model server (see HUGINN_MODEL_BASE_URL).
"""

from __future__ import annotations

import asyncio
import sys


async def _run_goal(goal: str) -> None:
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.runtime.engine import AgentEngine
    from app.runtime.limits import DEFAULT_LIMITS
    from app.runs.service import RunService
    from app.tasks.models import RunStatus
    from app.tasks.service import TaskService
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool
    from app.tools.executor import ToolExecutor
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

    ts = TaskService()
    rs = RunService()
    tracer = InMemoryTracer()

    task = ts.create(goal=goal)

    print(f"\nHuginn starting  task_id={task.id}")
    print(f"Goal: {goal}\n")

    engine = AgentEngine(
        provider=OpenAICompatibleProvider(),
        registry=registry,
        executor=executor,
        task_service=ts,
        run_service=rs,
        tracer=tracer,
        limits=DEFAULT_LIMITS,
    )

    result = await engine.run(task_id=task.id, goal=goal)

    print(f"\n{'─' * 60}")
    print(f"Status : {result.status.value.upper()}")
    print(f"Steps  : {result.steps_executed}")

    if result.status == RunStatus.COMPLETED:
        print(f"Result : {result.result}")
    else:
        print(f"Error  : {result.error}")

    print(f"{'─' * 60}")

    # Print trace summary
    traces = tracer.get_by_run(result.run_id)
    if traces:
        print(f"\nTrace ({len(traces)} steps):")
        for t in traces:
            action = t.parsed_action or {}
            action_type = action.get("type", "")
            lat = f"{t.latency_ms:.0f}ms" if t.latency_ms is not None else "?ms"
            if action_type == "tool":
                status_sym = "✓" if t.tool_result else "✗"
                extra = f"tool={t.tool_name}"
                if t.tool_attempt_count and t.tool_attempt_count > 1:
                    extra += f"  attempts={t.tool_attempt_count}"
                print(f"  Step {t.step_number:2d} [{status_sym}] {extra}  latency={lat}")
            elif action_type == "finish":
                print(f"  Step {t.step_number:2d} [→] finish  latency={lat}")
            else:
                # No parsed action — model output could not be parsed or was empty.
                code = t.tool_error_code or "error"
                print(f"  Step {t.step_number:2d} [✗] {code}  latency={lat}")


def main() -> None:
    """CLI entry point: ``python -m app.cli run <goal>``."""
    args = sys.argv[1:]

    if not args or args[0] != "run":
        print("Usage: python -m app.cli run \"<your goal>\"")
        sys.exit(1)

    if len(args) < 2:
        print("Error: please provide a goal string.")
        print('Example: python -m app.cli run "Find the largest number in the workspace files."')
        sys.exit(1)

    goal = " ".join(args[1:])
    asyncio.run(_run_goal(goal))


if __name__ == "__main__":
    main()
