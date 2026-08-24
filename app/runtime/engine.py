"""Agent execution engine — M1 refactor.

M1 changes:
    - Tool execution delegated entirely to ``ToolExecutor``.
    - Engine no longer owns: timeout, validation, retry, error classification.
    - Observations built via ``build_observation_from_result()``.
    - Traces include M1 tool fields (error_code, attempt_count, total_latency_ms).
    - ``ToolExecutionTimeoutError`` is no longer raised by the engine
      (timeouts are now handled inside the executor and returned as a result).
    - Constructor gains ``executor`` parameter; ``registry`` kept for schema access.

Execution flow (per step):
    1. create Step
    2. call ModelProvider.generate()
    3. parse_action() → ToolAction | FinishAction
    4a. FINISH → trace, complete run, return RunResult
    4b. TOOL   → executor.execute() → ToolExecutionResult
                 → build observation → append to context → trace → continue
    5. check max_steps
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Union

from app.actions.schemas import ActionParseError, FinishAction, ToolAction, parse_action
from app.models.base import Message, ModelProvider, ToolSchema
from app.models.openai_compatible import ProviderError
from app.runtime.errors import (
    ActionParsingError,
    AgentRuntimeError,
    MaxStepsExceededError,
    ModelExecutionError,
    ResumeNotAllowedError,
)
from app.runtime.limits import DEFAULT_LIMITS, RuntimeLimits
from app.runtime.prompts import (
    build_goal_message,
    build_observation_from_result,
    build_system_message,
)
from app.runtime.context import reconstruct_messages
from app.runtime.result import RunResult
from app.runs.service import RunService
from app.tasks.models import Run, RunStatus, Task, TaskStatus
from app.tasks.service import TaskService
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tracing.models import TraceRecord
from app.tracing.tracer import Tracer

logger = logging.getLogger(__name__)


class AgentEngine:
    """Orchestrates the full agent loop for a single Run.

    Args:
        provider:     Model backend to call for each reasoning step.
        registry:     Tool registry (used for schema generation only in M1).
        executor:     Tool executor that owns validation/timeout/retry logic.
        task_service: Service for reading and updating Task state.
        run_service:  Service for creating and updating Run/Step state.
        tracer:       Tracing sink that records each step.
        limits:       Runtime limits (max_steps, model timeout).
    """

    def __init__(
        self,
        provider: ModelProvider,
        registry: ToolRegistry,
        executor: ToolExecutor,
        task_service: TaskService,
        run_service: RunService,
        tracer: Tracer,
        limits: RuntimeLimits | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._executor = executor
        self._task_service = task_service
        self._run_service = run_service
        self._tracer = tracer
        self._limits = limits or DEFAULT_LIMITS

    # ---------------------------------------------------------------- public

    async def run(self, task_id: str, goal: str) -> RunResult:
        """Execute the agent loop.  Never raises — all failures go to RunResult.

        A *handled* runtime failure (e.g. bad model output, provider error)
        transitions the Task/Run to FAILED.  A process interruption
        (``KeyboardInterrupt`` / ``SystemExit`` / ``asyncio.CancelledError``)
        is **never** swallowed — it propagates so the Task/Run remain RUNNING,
        which is exactly what makes resumption possible.
        """
        task = self._task_service.get(task_id)
        run = self._run_service.create_run(task_id)

        task.mark_running()
        run.start()
        self._task_service.save(task)
        self._run_service.save(run)

        logger.info("Run started  task_id=%s  run_id=%s  goal=%r", task_id, run.id, goal)

        try:
            result = await self._execute_loop(
                task, run, goal,
                messages=[
                    build_system_message(self._registry.schemas()),
                    build_goal_message(goal),
                ],
                start_step=1,
            )
        except AgentRuntimeError as exc:
            steps = getattr(exc, "_steps_executed", 0)
            result = self._handle_failure(task, run, steps_executed=steps, error=str(exc))
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            # Process interruption — leave Task/Run RUNNING so they can resume.
            raise
        except Exception as exc:  # noqa: BLE001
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

    async def resume(self, run_id: str) -> RunResult:
        """Resume a previously interrupted Run on the same Task/Run.

        Steps:
            1. load Run, reject if not resumable (COMPLETED / FAILED)
            2. load Task
            3. load previous Steps/Traces
            4. reconstruct the model context from persisted execution data
            5. continue the SAME run from the next step number
            6. persist new Steps/Traces, reaching FINISH or a controlled failure

        A resumed run is **not** a new Run — ``run_id`` and ``task_id`` are
        preserved and step numbering continues from the last persisted step.
        """
        run = self._run_service.get_run(run_id)
        task = self._task_service.get(run.task_id)

        if run.status == RunStatus.COMPLETED:
            raise ResumeNotAllowedError(run_id, "already COMPLETED")
        if run.status == RunStatus.FAILED:
            raise ResumeNotAllowedError(run_id, "FAILED runs cannot be auto-resumed in M2")

        # A PENDING run (created but never started) is treated as resumable.
        if run.status == RunStatus.PENDING:
            run.start()
            task.mark_running()
            self._run_service.save(run)
            self._task_service.save(task)

        steps = self._run_service.get_steps(run.id)
        traces = self._tracer.get_by_run(run.id)
        messages = reconstruct_messages(
            goal=task.goal,
            tool_schemas=self._registry.schemas(),
            traces=traces,
        )

        logger.info(
            "Resuming run  task_id=%s  run_id=%s  prior_steps=%d",
            task.id, run.id, len(steps),
        )

        try:
            result = await self._execute_loop(
                task, run, task.goal,
                messages=messages,
                start_step=len(steps) + 1,
            )
        except AgentRuntimeError as exc:
            steps_executed = getattr(exc, "_steps_executed", len(steps))
            result = self._handle_failure(task, run, steps_executed=steps_executed, error=str(exc))
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected engine error during resume  run_id=%s", run.id)
            result = self._handle_failure(
                task, run, steps_executed=len(steps),
                error=f"Unexpected runtime error: {exc}",
            )

        logger.info(
            "Resumed run finished  run_id=%s  status=%s  steps=%d",
            run.id, result.status, result.steps_executed,
        )
        return result

    # --------------------------------------------------------------- private

    async def _execute_loop(
        self,
        task: Task,
        run: Run,
        goal: str,
        messages: list[Message],
        start_step: int,
    ) -> RunResult:
        """Inner loop — raises AgentRuntimeError on fatal failures.

        ``start_step`` lets ``resume()`` continue from a later step number
        while reusing a reconstructed ``messages`` history.
        """
        steps_executed = start_step - 1

        def _raise(exc: AgentRuntimeError) -> None:
            exc._steps_executed = steps_executed  # type: ignore[attr-defined]
            raise exc

        for step_number in range(start_step, self._limits.max_steps + 1):
            # Dev/test interruption hook: stop cleanly after N executed steps,
            # simulating a process crash without polluting normal semantics.
            if (
                self._limits.stop_after_steps is not None
                and steps_executed >= self._limits.stop_after_steps
            ):
                raise KeyboardInterrupt("Simulated process interruption")

            step = self._run_service.create_step(run.id)
            steps_executed = step.step_number
            step_start = time.monotonic()

            logger.debug("Step %d  run_id=%s", step_number, run.id)

            # -------------------------------------------------- model call
            model_input_snapshot = [{"role": m.role, "content": m.content} for m in messages]
            model_output: str | None = None

            try:
                model_response = await asyncio.wait_for(
                    self._provider.generate(messages, self._registry.schemas()),
                    timeout=self._limits.model_timeout_seconds,
                )
                model_output = model_response.content
            except asyncio.TimeoutError as exc:
                self._emit_failed_trace(
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    model_input=model_input_snapshot, model_output=None,
                    latency_ms=_elapsed_ms(step_start),
                )
                _raise(ModelExecutionError(
                    f"Model call timed out after {self._limits.model_timeout_seconds}s",
                    cause=exc,
                ))
            except ProviderError as exc:
                self._emit_failed_trace(
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    model_input=model_input_snapshot, model_output=None,
                    latency_ms=_elapsed_ms(step_start),
                )
                _raise(ModelExecutionError(f"Model provider error: {exc}", cause=exc))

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
                    model_input=model_input_snapshot, model_output=model_output,
                    latency_ms=_elapsed_ms(step_start),
                )
                _raise(ActionParsingError(
                    f"Could not parse model output as a valid action: {exc}",
                    raw_output=model_output,
                ))

            step.model_output = model_output
            step.parsed_action = parsed_dict
            messages.append(Message(role="assistant", content=model_output))

            # ------------------------------------------------- FINISH
            if isinstance(action, FinishAction):
                self._run_service.save_step(step)
                self._tracer.append(TraceRecord(
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    model_input=model_input_snapshot, model_output=model_output,
                    parsed_action=parsed_dict,
                    latency_ms=_elapsed_ms(step_start),
                ))
                run.complete()
                task.mark_completed()
                self._run_service.save(run)
                self._task_service.save(task)
                return RunResult(
                    task_id=task.id, run_id=run.id,
                    status=RunStatus.COMPLETED,
                    result=action.result,
                    steps_executed=steps_executed,
                )

            # -------------------------------------------------- TOOL
            assert isinstance(action, ToolAction)

            # Delegate entirely to the executor.
            tool_exec_result = await self._executor.execute(
                tool_name=action.tool,
                arguments=action.arguments,
            )

            # Build and append observation for the model.
            obs = build_observation_from_result(tool_exec_result)
            messages.append(obs)

            # Persist step execution state for later resumption.
            step.tool_name = tool_exec_result.tool_name
            step.tool_arguments = tool_exec_result.validated_arguments
            step.observation = obs.content
            step.tool_success = tool_exec_result.success
            step.tool_error = tool_exec_result.error
            step.tool_error_code = (
                tool_exec_result.error_code.value if tool_exec_result.error_code else None
            )
            self._run_service.save_step(step)

            # Emit trace with M1/M2 fields.
            self._tracer.append(TraceRecord(
                task_id=task.id, run_id=run.id, step_number=step_number,
                model_input=model_input_snapshot, model_output=model_output,
                parsed_action=parsed_dict,
                tool_name=tool_exec_result.tool_name,
                tool_arguments=tool_exec_result.validated_arguments,
                tool_result=tool_exec_result.output if tool_exec_result.success else None,
                tool_error=tool_exec_result.error,
                tool_error_code=tool_exec_result.error_code.value if tool_exec_result.error_code else None,
                tool_attempt_count=tool_exec_result.attempt_count,
                tool_total_latency_ms=tool_exec_result.total_latency_ms,
                tool_success=tool_exec_result.success,
                latency_ms=_elapsed_ms(step_start),
            ))

            if tool_exec_result.success:
                logger.debug(
                    "Tool %r succeeded  attempts=%d",
                    tool_exec_result.tool_name, tool_exec_result.attempt_count,
                )
            else:
                logger.debug(
                    "Tool %r failed  code=%s  attempts=%d",
                    tool_exec_result.tool_name,
                    tool_exec_result.error_code,
                    tool_exec_result.attempt_count,
                )

        # ------------------------------------------- max steps exceeded
        _raise(MaxStepsExceededError(self._limits.max_steps))

    def _handle_failure(
        self, task: Task, run: Run, steps_executed: int, error: str
    ) -> RunResult:
        run.fail(error=error)
        task.mark_failed()
        self._run_service.save(run)
        self._task_service.save(task)
        return RunResult(
            task_id=task.id, run_id=run.id,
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
        self._tracer.append(TraceRecord(
            task_id=task_id, run_id=run_id, step_number=step_number,
            model_input=model_input, model_output=model_output,
            latency_ms=latency_ms,
        ))


# ---------------------------------------------------------------------------
# Helpers (unchanged from M0B)
# ---------------------------------------------------------------------------


def _elapsed_ms(start: float) -> float:
    return (time.monotonic() - start) * 1000.0


def _extract_json(text: str) -> dict[str, Any]:
    if not text or not text.strip():
        raise ValueError("Model returned empty output")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        inner_lines = lines[1:]
        if inner_lines and inner_lines[-1].strip() == "```":
            inner_lines = inner_lines[:-1]
        cleaned = "\n".join(inner_lines).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"Model output parsed as {type(parsed).__name__}, expected dict")
    return parsed
