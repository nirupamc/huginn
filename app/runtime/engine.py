"""Agent execution engine — M0B implementation.

Execution flow per run:

    Task PENDING → RUNNING
    Run  PENDING → RUNNING
    ┌─────────────────────────────────────────┐
    │  loop (step_number = 1, 2, …)           │
    │  1. create Step                          │
    │  2. call ModelProvider.generate()        │
    │  3. extract JSON from ModelResponse      │
    │  4. parse_action() → ToolAction|Finish   │
    │  5a. TOOL → execute tool → observe       │
    │  5b. FINISH → record, break              │
    │  6. append TraceRecord                   │
    │  7. check max_steps                      │
    └─────────────────────────────────────────┘
    Run  → COMPLETED | FAILED
    Task → COMPLETED | FAILED
    return RunResult
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Union

from app.actions.schemas import ActionParseError, FinishAction, ToolAction, parse_action
from app.models.base import Message, ModelProvider, ToolSchema
from app.models.openai_compatible import ProviderError
from app.runtime.errors import (
    ActionParsingError,
    AgentRuntimeError,
    MaxStepsExceededError,
    ModelExecutionError,
    ToolExecutionTimeoutError,
)
from app.runtime.limits import DEFAULT_LIMITS, RuntimeLimits
from app.runtime.prompts import (
    build_goal_message,
    build_observation_message,
    build_system_message,
)
from app.runtime.result import RunResult
from app.runs.service import RunService
from app.tasks.models import Run, RunStatus, Task, TaskStatus
from app.tasks.service import TaskService
from app.tools.registry import ToolNotFoundError, ToolRegistry
from app.tracing.models import TraceRecord
from app.tracing.tracer import InMemoryTracer

logger = logging.getLogger(__name__)


class AgentEngine:
    """Orchestrates the full agent loop for a single Run.

    Args:
        provider:     Model backend to call for each reasoning step.
        registry:     Tool registry used to resolve TOOL actions.
        task_service: Service for reading and updating Task state.
        run_service:  Service for creating and updating Run/Step state.
        tracer:       Tracing sink that records each step.
        limits:       Runtime limits (max_steps, timeouts).
    """

    def __init__(
        self,
        provider: ModelProvider,
        registry: ToolRegistry,
        task_service: TaskService,
        run_service: RunService,
        tracer: InMemoryTracer,
        limits: RuntimeLimits | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._task_service = task_service
        self._run_service = run_service
        self._tracer = tracer
        self._limits = limits or DEFAULT_LIMITS

    # ---------------------------------------------------------------- public

    async def run(self, task_id: str, goal: str) -> RunResult:
        """Execute the agent loop for *task_id* with the given *goal*.

        Creates a new Run, runs the loop until FINISH or a terminal error,
        updates Task and Run status consistently, and returns a ``RunResult``.

        This method never raises ``AgentRuntimeError`` — all failures are
        captured and surfaced through the ``RunResult``.

        Args:
            task_id: ID of the Task to execute.
            goal:    Natural-language goal string.

        Returns:
            ``RunResult`` with terminal status, result or error, and step count.
        """
        task = self._task_service.get(task_id)
        run = self._run_service.create_run(task_id)

        task.mark_running()
        run.start()

        logger.info(
            "Run started  task_id=%s  run_id=%s  goal=%r",
            task_id, run.id, goal,
        )

        steps_so_far = 0
        try:
            result = await self._execute_loop(task, run, goal)
        except AgentRuntimeError as exc:
            # _execute_loop stores the step count on the exception when known
            steps = getattr(exc, "_steps_executed", 0)
            result = self._handle_failure(task, run, steps_executed=steps, error=str(exc))
        except Exception as exc:  # noqa: BLE001 — final safety net
            logger.exception("Unexpected engine error  run_id=%s", run.id)
            result = self._handle_failure(
                task, run, steps_executed=0,
                error=f"Unexpected runtime error: {exc}",
            )

        logger.info(
            "Run finished  run_id=%s  status=%s  steps=%d",
            run.id, result.status, result.steps_executed,
        )
        return result

    # --------------------------------------------------------------- private

    async def _execute_loop(
        self,
        task: Task,
        run: Run,
        goal: str,
    ) -> RunResult:
        """Inner execution loop.  Raises ``AgentRuntimeError`` on failure.

        All raised ``AgentRuntimeError`` subclasses have ``_steps_executed``
        set to the number of steps completed before the error occurred.
        """
        tool_schemas: list[ToolSchema] = self._registry.schemas()
        messages: list[Message] = [
            build_system_message(tool_schemas),
            build_goal_message(goal),
        ]

        steps_executed = 0

        def _raise(exc: AgentRuntimeError) -> None:
            """Stamp step count onto the exception and raise it."""
            exc._steps_executed = steps_executed  # type: ignore[attr-defined]
            raise exc

        for step_number in range(1, self._limits.max_steps + 1):
            step = self._run_service.create_step(run.id)
            steps_executed = step_number
            step_start = time.monotonic()

            logger.debug("Step %d  run_id=%s", step_number, run.id)

            # -------------------------------------------------- model call
            model_input_snapshot = [{"role": m.role, "content": m.content} for m in messages]
            model_output: str | None = None

            try:
                model_response = await asyncio.wait_for(
                    self._provider.generate(messages, tool_schemas),
                    timeout=self._limits.model_timeout_seconds,
                )
                model_output = model_response.content
            except asyncio.TimeoutError as exc:
                self._emit_failed_trace(
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    model_input=model_input_snapshot,
                    model_output=model_output,
                    latency_ms=_elapsed_ms(step_start),
                )
                _raise(ModelExecutionError(
                    f"Model call timed out after {self._limits.model_timeout_seconds}s",
                    cause=exc,
                ))
            except ProviderError as exc:
                self._emit_failed_trace(
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    model_input=model_input_snapshot,
                    model_output=model_output,
                    latency_ms=_elapsed_ms(step_start),
                )
                _raise(ModelExecutionError(
                    f"Model provider error: {exc}",
                    cause=exc,
                ))

            # ---------------------------------------------- parse action
            action: Union[ToolAction, FinishAction]
            parsed_dict: dict[str, Any] | None = None

            try:
                raw_dict = _extract_json(model_output)
                action = parse_action(raw_dict)
                parsed_dict = raw_dict
            except (ActionParseError, ValueError, json.JSONDecodeError) as exc:
                self._emit_failed_trace(
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    model_input=model_input_snapshot,
                    model_output=model_output,
                    latency_ms=_elapsed_ms(step_start),
                )
                _raise(ActionParsingError(
                    f"Could not parse model output as a valid action: {exc}",
                    raw_output=model_output,
                ))

            # ---------------------------------------- append assistant turn
            messages.append(Message(role="assistant", content=model_output))

            # ------------------------------------------------- FINISH
            if isinstance(action, FinishAction):
                latency = _elapsed_ms(step_start)
                self._tracer.append(TraceRecord(
                    task_id=task.id,
                    run_id=run.id,
                    step_number=step_number,
                    model_input=model_input_snapshot,
                    model_output=model_output,
                    parsed_action=parsed_dict,
                    latency_ms=latency,
                ))
                run.complete()
                task.mark_completed()
                return RunResult(
                    task_id=task.id,
                    run_id=run.id,
                    status=RunStatus.COMPLETED,
                    result=action.result,
                    steps_executed=steps_executed,
                )

            # -------------------------------------------------- TOOL
            assert isinstance(action, ToolAction)
            tool_name = action.tool
            tool_arguments = action.arguments

            tool_result_str: str | None = None
            tool_error_str: str | None = None

            # Resolve tool — unknown tool is a controlled observation, not a crash
            try:
                tool = self._registry.get(tool_name)
            except ToolNotFoundError:
                tool_error_str = f"Unknown tool: '{tool_name}'. Available tools: {[t.name for t in self._registry.list()]}"
                obs = build_observation_message(
                    tool_name=tool_name,
                    success=False,
                    output=None,
                    error=tool_error_str,
                )
                messages.append(obs)
                latency = _elapsed_ms(step_start)
                self._tracer.append(TraceRecord(
                    task_id=task.id,
                    run_id=run.id,
                    step_number=step_number,
                    model_input=model_input_snapshot,
                    model_output=model_output,
                    parsed_action=parsed_dict,
                    tool_name=tool_name,
                    tool_arguments=tool_arguments,
                    tool_error=tool_error_str,
                    latency_ms=latency,
                ))
                continue

            # Execute tool with timeout
            try:
                tool_result = await asyncio.wait_for(
                    tool.execute(tool_arguments),
                    timeout=self._limits.tool_timeout_seconds,
                )
            except asyncio.TimeoutError as exc:
                latency = _elapsed_ms(step_start)
                self._tracer.append(TraceRecord(
                    task_id=task.id,
                    run_id=run.id,
                    step_number=step_number,
                    model_input=model_input_snapshot,
                    model_output=model_output,
                    parsed_action=parsed_dict,
                    tool_name=tool_name,
                    tool_arguments=tool_arguments,
                    tool_error=f"Tool timed out after {self._limits.tool_timeout_seconds}s",
                    latency_ms=latency,
                ))
                _raise(ToolExecutionTimeoutError(tool_name, self._limits.tool_timeout_seconds))

            if tool_result.success:
                tool_result_str = tool_result.output
                logger.debug("Tool %r succeeded  output=%r", tool_name, tool_result_str)
            else:
                tool_error_str = tool_result.error
                logger.debug("Tool %r failed  error=%r", tool_name, tool_error_str)

            # Append observation for the model
            obs = build_observation_message(
                tool_name=tool_name,
                success=tool_result.success,
                output=tool_result.output,
                error=tool_result.error,
            )
            messages.append(obs)

            latency = _elapsed_ms(step_start)
            self._tracer.append(TraceRecord(
                task_id=task.id,
                run_id=run.id,
                step_number=step_number,
                model_input=model_input_snapshot,
                model_output=model_output,
                parsed_action=parsed_dict,
                tool_name=tool_name,
                tool_arguments=tool_arguments,
                tool_result=tool_result_str,
                tool_error=tool_error_str,
                latency_ms=latency,
            ))

        # ------------------------------------------- max steps exceeded
        _raise(MaxStepsExceededError(self._limits.max_steps))

    def _handle_failure(
        self,
        task: Task,
        run: Run,
        steps_executed: int,
        error: str,
    ) -> RunResult:
        """Mark run and task as FAILED and return a RunResult."""
        run.fail()
        task.mark_failed()
        return RunResult(
            task_id=task.id,
            run_id=run.id,
            status=RunStatus.FAILED,
            error=error,
            steps_executed=steps_executed,
        )

    def _emit_failed_trace(
        self,
        *,
        task_id: str,
        run_id: str,
        step_number: int,
        model_input: list[dict[str, Any]] | None,
        model_output: str | None,
        latency_ms: float,
    ) -> None:
        """Emit a partial trace record when a step fails before completion."""
        self._tracer.append(TraceRecord(
            task_id=task_id,
            run_id=run_id,
            step_number=step_number,
            model_input=model_input,
            model_output=model_output,
            latency_ms=latency_ms,
        ))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _elapsed_ms(start: float) -> float:
    """Return elapsed milliseconds since *start* (from ``time.monotonic()``)."""
    return (time.monotonic() - start) * 1000.0


def _extract_json(text: str) -> dict[str, Any]:
    """Extract a JSON object from model output text.

    The model is supposed to return bare JSON but may wrap it in markdown
    fences.  This function strips common wrappers before parsing.

    Args:
        text: Raw model output string.

    Returns:
        Parsed dictionary.

    Raises:
        json.JSONDecodeError: If the text cannot be parsed as JSON.
        ValueError:           If the parsed value is not a dict.
    """
    if not text or not text.strip():
        raise ValueError("Model returned empty output")

    cleaned = text.strip()

    # Strip ```json ... ``` or ``` ... ``` fences
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        # drop first line (```json or ```) and last line (```)
        inner_lines = lines[1:]
        if inner_lines and inner_lines[-1].strip() == "```":
            inner_lines = inner_lines[:-1]
        cleaned = "\n".join(inner_lines).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"Model output parsed as {type(parsed).__name__}, expected dict")
    return parsed
