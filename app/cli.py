"""Minimal CLI entry point for manual Huginn testing (M2).

Usage::

    python -m app.cli run "Inspect the files in the demo workspace and determine which contains the largest number."
    python -m app.cli run "..." --stop-after 3      # simulate a crash after 3 steps
    python -m app.cli resume <run_id>               # continue an interrupted run

The CLI talks to the same durable SQLite database as the API (default
``sqlite:///./data/huginn.db``), so a run started in one process can be
resumed in another.

Requires a real OpenAI-compatible model server (see HUGINN_MODEL_BASE_URL).
"""

from __future__ import annotations

import argparse
import asyncio
import sys


async def _run_goal(goal: str, stop_after: int | None) -> None:
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.persistence.context import build_app_context
    from app.runtime.limits import DEFAULT_LIMITS, RuntimeLimits
    from app.tasks.models import RunStatus

    ctx = build_app_context()
    task = ctx.task_service.create(goal=goal)

    limits = DEFAULT_LIMITS
    if stop_after is not None:
        limits = RuntimeLimits(
            max_steps=DEFAULT_LIMITS.max_steps,
            model_timeout_seconds=DEFAULT_LIMITS.model_timeout_seconds,
            tool_timeout_seconds=DEFAULT_LIMITS.tool_timeout_seconds,
            stop_after_steps=stop_after,
        )

    engine = ctx.build_engine(OpenAICompatibleProvider(), limits=limits)

    print(f"\nHuginn starting  task_id={task.id}")
    print(f"Goal: {goal}\n")

    try:
        result = await engine.run(task_id=task.id, goal=goal)
    except KeyboardInterrupt:
        # The engine created exactly one Run for this Task before the
        # simulated interruption and persisted it as RUNNING — recover its
        # actual ID from durable storage so the resume command is usable.
        runs = ctx.run_service.list_runs_for_task(task.id)
        run_id = runs[-1].id if runs else None

        print(f"\n{'─' * 60}")
        print("PROCESS INTERRUPTION (simulated) — Run left RUNNING.")
        print(f"task_id={task.id}")
        if run_id is not None:
            print(f"run_id={run_id}")
            print()
            print("Resume with:")
            print(f"python -m app.cli resume {run_id}")
        else:
            print("Resume with:")
            print("python -m app.cli resume <run_id>")
        print(f"{'─' * 60}")
        return

    _print_result(result, ctx)


async def _resume_run(run_id: str) -> None:
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.persistence.context import build_app_context
    from app.runtime.limits import DEFAULT_LIMITS
    from app.tasks.models import RunStatus

    ctx = build_app_context()
    engine = ctx.build_engine(OpenAICompatibleProvider(), limits=DEFAULT_LIMITS)

    print(f"\nHuginn resuming  run_id={run_id}\n")

    try:
        result = await engine.resume(run_id)
    except Exception as exc:  # surface resume-eligibility errors clearly
        print(f"Resume failed: {exc}")
        sys.exit(1)

    _print_result(result, ctx)


def _print_result(result, ctx) -> None:
    from app.tasks.models import RunStatus

    print(f"\n{'─' * 60}")
    print(f"Status : {result.status.value.upper()}")
    print(f"Steps  : {result.steps_executed}")

    if result.status == RunStatus.COMPLETED:
        print(f"Result : {result.result}")
    else:
        print(f"Error  : {result.error}")

    print(f"{'─' * 60}")

    traces = ctx.tracer.get_by_run(result.run_id)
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
                code = t.tool_error_code or "error"
                print(f"  Step {t.step_number:2d} [✗] {code}  latency={lat}")


def main() -> None:
    """CLI entry point."""
    if len(sys.argv) < 2:
        print('Usage: python -m app.cli run "<goal>" [--stop-after N]')
        print("       python -m app.cli resume <run_id>")
        sys.exit(1)

    command = sys.argv[1]

    if command == "run":
        args = sys.argv[2:]
        stop_after: int | None = None
        if "--stop-after" in args:
            idx = args.index("--stop-after")
            if idx + 1 >= len(args):
                print("Error: --stop-after requires a number.")
                sys.exit(1)
            stop_after = int(args[idx + 1])
            args = args[:idx] + args[idx + 2 :]
        goal = " ".join(args)
        if not goal:
            print('Error: please provide a goal string.')
            sys.exit(1)
        asyncio.run(_run_goal(goal, stop_after))
    elif command == "resume":
        if len(sys.argv) < 3:
            print("Error: please provide a run_id.")
            print("Example: python -m app.cli resume <run_id>")
            sys.exit(1)
        asyncio.run(_resume_run(sys.argv[2]))
    else:
        print(f"Unknown command: {command}")
        print('Usage: python -m app.cli run "<goal>" [--stop-after N]')
        print("       python -m app.cli resume <run_id>")
        sys.exit(1)


if __name__ == "__main__":
    main()
