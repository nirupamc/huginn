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
import uuid
from typing import Any, Union

from app.actions.schemas import ActionParseError, FinishAction, ToolAction, parse_action
from app.approvals.errors import (
    AlreadyDecidedError,
    ApprovalRequiredError,
    RunNotWaitingForApprovalError,
)
from app.approvals.models import (
    ApprovalContext,
    ApprovalPolicyResult,
    ApprovalRequest,
    ApprovalStatus,
    PolicyOutcome,
)
from app.approvals.policy import MetadataApprovalPolicy
from app.approvals.service import ApprovalService
from app.config import settings
from app.memory.base import MemoryProvider, provider_kind
from app.memory.models import MemoryEvent, MemoryItem, MemoryRetrievalRecord, MemoryRetrievalResult, MemoryWriteRecord, MemoryWriteResult
from app.memory.null import NullMemoryProvider
from app.memory.service import MemoryService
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
    build_observation_from_result,
    build_observation_message,
)
from app.runtime.context import reconstruct_messages
from app.runtime.result import RunResult
from app.runs.service import RunService
from app.tasks.models import Run, RunStatus, Task, TaskStatus
from app.tasks.service import TaskService
from app.telemetry.context import reset_run_correlation, set_run_correlation
from app.telemetry.models import (
    ApprovalPayload,
    MemoryPayload,
    ModelCallPayload,
    RunLifecyclePayload,
    TelemetryEvent,
    TelemetryEventType,
    ToolCallPayload,
)
from app.telemetry.metrics import compute_run_metrics
from app.telemetry.service import TelemetryService
from app.tools.errors import ToolErrorCode
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tools.result import ToolExecutionResult
from app.tracing.models import TraceRecord
from app.tracing.tracer import Tracer

from datetime import datetime, timezone


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())

logger = logging.getLogger("huginn.runtime")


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
        memory_provider: MemoryProvider | None = None,
        memory_service: MemoryService | None = None,
        approval_service: "object | None" = None,
        approval_policy: "object | None" = None,
        telemetry_service: "TelemetryService | None" = None,
        limits: RuntimeLimits | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._executor = executor
        self._task_service = task_service
        self._run_service = run_service
        self._tracer = tracer
        self._memory_provider = memory_provider or NullMemoryProvider()
        self._memory_service = memory_service or MemoryService()
        # approval_policy default needs the registry -> build after assignment.
        self._approval_service = approval_service or ApprovalService()
        self._telemetry_service = telemetry_service or TelemetryService()
        self._limits = limits or DEFAULT_LIMITS
        self._approval_policy = approval_policy or MetadataApprovalPolicy(self._registry)

    # ------------------------------------------------------------- telemetry

    def _emit(
        self,
        event_type: TelemetryEventType,
        *,
        task_id: str,
        run_id: str,
        step_number: int | None = None,
        duration_ms: float | None = None,
        success: bool | None = None,
        error_code: str | None = None,
        payload: dict | None = None,
        timestamp=None,
    ) -> None:
        """Record one telemetry event.  Never raises (§31 policy).

        Telemetry writes use their own transaction, separate from execution
        state; a recording failure is logged and the Run continues.
        """
        event = TelemetryEvent(
            task_id=task_id,
            run_id=run_id,
            step_number=step_number,
            event_type=event_type,
            duration_ms=duration_ms,
            success=success,
            error_code=error_code,
            payload=payload or {},
        )
        if timestamp is not None:
            event.timestamp = timestamp
        try:
            self._telemetry_service.record(event)
        except Exception as exc:  # noqa: BLE001 — belt & braces around service
            logger.warning(
                "telemetry emit failed  type=%s  run_id=%s  error=%r",
                event_type.value, run_id, exc,
            )

    def _emit_tool_outcome(
        self,
        result: ToolExecutionResult,
        *,
        task_id: str,
        run_id: str,
        step_number: int,
        wall_ms: float,
    ) -> None:
        """Translate a ToolExecutionResult into durable telemetry.

        Logical tool call = one COMPLETED or FAILED event (model-issued
        ToolAction).  Each non-final failed attempt additionally produces one
        TOOL_RETRY event carrying its own recorded latency/error code — so
        attempt counts stay consistent with ``ToolExecutionResult.attempts``.
        """
        attempts = list(result.attempts)
        for rec in attempts[:-1]:
            if rec.success:
                continue
            self._emit(
                TelemetryEventType.TOOL_RETRY,
                task_id=task_id, run_id=run_id, step_number=step_number,
                success=False,
                duration_ms=rec.latency_ms,
                error_code=rec.error_code.value if rec.error_code else None,
                timestamp=rec.started_at,
                payload=ToolCallPayload(
                    tool_name=result.tool_name,
                    attempt=rec.attempt_number,
                    trigger=rec.error_code.value if rec.error_code else "UNKNOWN",
                    error_message=(rec.error or "")[:500] or None,
                ).model_dump(),
            )

        output_summary = None
        if result.success and result.output:
            output_summary = result.output[:200]
        error_message = (result.error or "")[:500] or None

        self._emit(
            TelemetryEventType.TOOL_CALL_COMPLETED
            if result.success
            else TelemetryEventType.TOOL_CALL_FAILED,
            task_id=task_id, run_id=run_id, step_number=step_number,
            success=result.success,
            duration_ms=wall_ms,
            error_code=result.error_code.value if result.error_code else None,
            payload=ToolCallPayload(
                tool_name=result.tool_name,
                arguments=dict(result.validated_arguments),
                attempt_count=max(1, result.attempt_count),
                retryable=result.retryable if not result.success else None,
                output_summary=output_summary,
                error_message=error_message,
            ).model_dump(),
        )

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
        self._emit(
            TelemetryEventType.RUN_STARTED,
            task_id=task.id, run_id=run.id, success=True,
            payload=RunLifecyclePayload(status=RunStatus.RUNNING.value).model_dump(),
        )

        # M8 — route once per Run (persisted on the Run; never rerouted on resume)
        await self._maybe_route(run, task, goal)

        # M3 — retrieve long-term memory exactly once (for a new Run).
        retrieval = await self._retrieve_memory(task, run, goal)

        try:
            result = await self._execute_loop(
                task, run, goal,
                messages=reconstruct_messages(
                    goal=goal,
                    tool_schemas=self._registry.schemas(),
                    traces=[],
                    memory_items=retrieval.items if retrieval else None,
                    memory_context_text=retrieval.context_text if retrieval else None,
                ),
                start_step=1,
            )
        except AgentRuntimeError as exc:
            steps = getattr(exc, "_steps_executed", 0)
            result = self._handle_failure(task, run, steps_executed=steps, error=str(exc),
                                          error_code=type(exc).__name__)
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            # Process interruption — leave Task/Run RUNNING so they can resume.
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected engine error  run_id=%s", run.id)
            result = self._handle_failure(
                task, run, steps_executed=0,
                error=f"Unexpected runtime error: {exc}",
                error_code="UNEXPECTED_ERROR",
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

        if run.status == RunStatus.WAITING_FOR_APPROVAL:
            approval = self._approval_service.get_pending_for_run(run.id)
            raise ApprovalRequiredError(run.id, approval.id if approval else None)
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

        logger.info(
            "Resuming run  task_id=%s  run_id=%s  prior_steps=%d",
            task.id, run.id, len(self._run_service.get_steps(run.id)),
        )
        self._emit(
            TelemetryEventType.RUN_RESUMED,
            task_id=task.id, run_id=run.id, success=True,
            payload=RunLifecyclePayload(reason="resume").model_dump(),
        )

        # M8 — resume reuses the Run's pinned provider (never reroutes).
        await self._maybe_route(run, task, goal=task.goal)

        # M3 — reuse the persisted memory snapshot (do NOT re-query the
        # provider during resume so the resumed context is deterministic).
        retrieval = self._memory_service.get_retrieval(run.id)

        steps = self._run_service.get_steps(run.id)
        traces = self._tracer.get_by_run(run.id)
        messages = reconstruct_messages(
            goal=task.goal,
            tool_schemas=self._registry.schemas(),
            traces=traces,
            memory_items=[MemoryItem(**i) for i in retrieval.items] if retrieval else None,
            memory_context_text=retrieval.context_text if retrieval else None,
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
            result = self._handle_failure(task, run, steps_executed=steps_executed, error=str(exc),
                                          error_code=type(exc).__name__)
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected engine error during resume  run_id=%s", run.id)
            result = self._handle_failure(
                task, run, steps_executed=len(steps),
                error=f"Unexpected runtime error: {exc}",
                error_code="UNEXPECTED_ERROR",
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
            model_call_started = time.monotonic()
            # M8 — telemetry identifies the routed provider/model (never ambiguous)
            provider_name = run.selected_provider or type(self._provider).__name__
            selected_model = run.selected_model

            self._emit(
                TelemetryEventType.MODEL_CALL_STARTED,
                task_id=task.id, run_id=run.id, step_number=step_number, success=True,
                payload=ModelCallPayload(
                    provider=provider_name, model=selected_model,
                    message_count=len(messages),
                ).model_dump(),
            )

            try:
                model_response = await asyncio.wait_for(
                    self._provider.generate(messages, self._registry.schemas()),
                    timeout=self._limits.model_timeout_seconds,
                )
                model_output = model_response.content
            except asyncio.TimeoutError as exc:
                self._emit(
                    TelemetryEventType.MODEL_CALL_FAILED,
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    success=False,
                    duration_ms=_elapsed_ms(model_call_started),
                    error_code="MODEL_TIMEOUT",
                    payload=ModelCallPayload(
                        provider=provider_name,
                        message_count=len(messages),
                        error_message=f"Model call timed out after {self._limits.model_timeout_seconds}s",
                    ).model_dump(),
                )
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
                self._emit(
                    TelemetryEventType.MODEL_CALL_FAILED,
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    success=False,
                    duration_ms=_elapsed_ms(model_call_started),
                    error_code="PROVIDER_ERROR",
                    payload=ModelCallPayload(
                        provider=provider_name,
                        message_count=len(messages),
                        error_message=str(exc)[:500],
                    ).model_dump(),
                )
                self._emit_failed_trace(
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    model_input=model_input_snapshot, model_output=None,
                    latency_ms=_elapsed_ms(step_start),
                )
                _raise(ModelExecutionError(f"Model provider error: {exc}", cause=exc))

            # Usage is recorded only when the provider reports it — never estimated.
            finish_reason = None
            try:
                raw_choices = (model_response.raw or {}).get("choices") or []
                if raw_choices:
                    finish_reason = raw_choices[0].get("finish_reason")
            except Exception:  # noqa: BLE001 — best-effort metadata only
                finish_reason = None
            usage = model_response.usage
            self._emit(
                TelemetryEventType.MODEL_CALL_COMPLETED,
                task_id=task.id, run_id=run.id, step_number=step_number,
                success=True,
                duration_ms=_elapsed_ms(model_call_started),
                payload=ModelCallPayload(
                    provider=provider_name,
                    model=model_response.model or selected_model or getattr(self._provider, "_model_name", None),
                    message_count=len(messages),
                    finish_reason=finish_reason,
                    prompt_tokens=usage.prompt_tokens if usage else None,
                    completion_tokens=usage.completion_tokens if usage else None,
                    total_tokens=usage.total_tokens if usage else None,
                ).model_dump(),
            )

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

                self._emit(
                    TelemetryEventType.RUN_COMPLETED,
                    task_id=task.id, run_id=run.id, success=True,
                    payload=RunLifecyclePayload(
                        status=RunStatus.COMPLETED.value,
                        steps_executed=steps_executed,
                    ).model_dump(),
                )

                # M3 — emit a completion event to the memory layer.  A write
                # failure is recorded as a warning; it must never turn a
                # COMPLETED run back into FAILED.
                await self._record_completion_event(task, run, goal, action.result)

                return RunResult(
                    task_id=task.id, run_id=run.id,
                    status=RunStatus.COMPLETED,
                    result=action.result,
                    steps_executed=steps_executed,
                )

            # -------------------------------------------------- TOOL (M4)
            assert isinstance(action, ToolAction)

            # Persist the model's selected action (so it survives restart even
            # before the tool is executed).  The assistant message was already
            # appended once after parsing — never append it twice.
            step.tool_name = action.tool
            step.tool_arguments = action.arguments

            # ----------------------------- approval gate (between parse & exec)
            policy_result = await self._evaluate_approval(
                task, run, step_number, action, goal,
            )

            if policy_result.outcome is PolicyOutcome.DENY:
                # Policy DENY: do NOT execute, do NOT pause.  Give the model a
                # structured denial observation and continue reasoning.
                self._emit(
                    TelemetryEventType.POLICY_DENIED,
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    success=False, error_code=ToolErrorCode.APPROVAL_DENIED.value,
                    payload=ApprovalPayload(
                        tool_name=action.tool,
                        reason=policy_result.reason,
                        policy_name=policy_result.policy_name,
                    ).model_dump(),
                )
                await self._record_denial(
                    task=task, run=run, step=step, step_number=step_number,
                    action=action,
                    model_input_snapshot=model_input_snapshot,
                    model_output=model_output, parsed_dict=parsed_dict,
                    step_start=step_start, messages=messages,
                    error_text="Action denied by policy",
                )
                continue

            if policy_result.outcome is PolicyOutcome.ASK:
                # Persist the approval request, pause the Run, return control.
                approval = self._approval_service.create(
                    ApprovalRequest(
                        task_id=task.id,
                        run_id=run.id,
                        step_number=step_number,
                        tool_name=action.tool,
                        tool_arguments=dict(action.arguments),
                        reason=policy_result.reason,
                        status=ApprovalStatus.PENDING,
                        policy_name=policy_result.policy_name,
                        risk_level=policy_result.risk_level,
                        tool_description=policy_result.tool_description,
                        metadata={"goal": goal},
                        created_at=_now(),
                    )
                )
                self._run_service.save_step(step)
                self._tracer.append(TraceRecord(
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    model_input=model_input_snapshot, model_output=model_output,
                    parsed_action=parsed_dict,
                    latency_ms=_elapsed_ms(step_start),
                ))
                self._emit(
                    TelemetryEventType.APPROVAL_REQUESTED,
                    task_id=task.id, run_id=run.id, step_number=step_number,
                    success=True,
                    payload=ApprovalPayload(
                        approval_id=approval.id,
                        tool_name=action.tool,
                        reason=policy_result.reason,
                        risk_level=policy_result.risk_level,
                        policy_name=policy_result.policy_name,
                        arguments=dict(action.arguments),
                    ).model_dump(),
                )
                run.wait_for_approval()
                self._run_service.save(run)
                self._emit(
                    TelemetryEventType.RUN_PAUSED,
                    task_id=task.id, run_id=run.id, success=True,
                    payload=RunLifecyclePayload(
                        reason="approval",
                        status=RunStatus.WAITING_FOR_APPROVAL.value,
                        approval_id=approval.id,
                    ).model_dump(),
                )
                logger.info(
                    "Run WAITING_FOR_APPROVAL  run_id=%s  approval_id=%s  tool=%s",
                    run.id, approval.id, action.tool,
                )
                return RunResult(
                    task_id=task.id, run_id=run.id,
                    status=RunStatus.WAITING_FOR_APPROVAL,
                    approval_request_id=approval.id,
                    steps_executed=steps_executed,
                )

            # ALLOW: execute the tool exactly as the pre-M4 flow did.
            tool_exec_result = await self._execute_tool_action(
                task, run, step_number, step, action,
                model_input_snapshot, model_output, parsed_dict, step_start, messages,
            )
            if tool_exec_result is not None:
                return tool_exec_result  # FINISH-style terminal result (e.g. max steps)

        # ------------------------------------------- max steps exceeded
        _raise(MaxStepsExceededError(self._limits.max_steps))

    async def _execute_tool_action(
        self,
        task, run, step_number, step, action: "ToolAction",
        model_input_snapshot, model_output, parsed_dict, step_start, messages,
    ) -> "RunResult | None":
        """Run a tool with ALLOW policy outcome and append its observation.

        Returns ``None`` on success (loop continues) — kept as a small
        helper so the approval branch and the approved-continuation reuse the
        exact same execution/shaping logic.
        """
        self._emit(
            TelemetryEventType.TOOL_CALL_STARTED,
            task_id=task.id, run_id=run.id, step_number=step_number, success=True,
            payload=ToolCallPayload(tool_name=action.tool).model_dump(),
        )
        # Publish run correlation so tools (MCP adapters) can stamp their
        # supplemental telemetry onto this Run's timeline (M7).
        _corr_token = set_run_correlation(task.id, run.id, step_number)
        try:
            started_mono = time.monotonic()
            tool_exec_result = await self._executor.execute(
                tool_name=action.tool,
                arguments=action.arguments,
            )
        finally:
            reset_run_correlation(_corr_token)
        self._emit_tool_outcome(
            tool_exec_result, task_id=task.id, run_id=run.id,
            step_number=step_number, wall_ms=_elapsed_ms(started_mono),
        )

        # Build and append observation for the model.
        obs = build_observation_from_result(tool_exec_result)
        messages.append(obs)

        # Persist step execution state for later resumption.
        step.tool_name = action.tool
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
        return None  # signal: loop should continue

    async def _record_denial(
        self, *, task, run, step, step_number: int, action: "ToolAction",
        model_input_snapshot, model_output, parsed_dict,
        step_start, messages, error_text: str,
    ) -> None:
        """Record a denial (policy or human) without executing the tool.

        Appends the structured denial observation to *messages*, persists the
        Step execution state and updates the Step's trace record in place so
        context reconstruction yields assistant-action → observation order.
        """
        obs = build_observation_message(
            tool_name=action.tool,
            success=False,
            output=None,
            error=error_text,
            error_code=ToolErrorCode.APPROVAL_DENIED.value,
            attempt_count=0,
        )
        messages.append(obs)

        step.observation = obs.content
        step.tool_success = False
        step.tool_error = error_text
        step.tool_error_code = ToolErrorCode.APPROVAL_DENIED.value
        self._run_service.save_step(step)

        self._tracer.save(self._updated_trace(
            task, run, step_number,
            model_input=model_input_snapshot, model_output=model_output,
            parsed_action=parsed_dict,
            tool_name=action.tool,
            tool_arguments=dict(action.arguments),
            tool_result=None,
            tool_error=error_text,
            tool_error_code=ToolErrorCode.APPROVAL_DENIED.value,
            tool_attempt_count=0,
            tool_success=False,
            latency_ms=_elapsed_ms(step_start),
        ))
        logger.info(
            "Tool %r denied (%s — no execution)  run_id=%s",
            action.tool, error_text.lower(), run.id,
        )

    def _pause_trace_id(self, run_id: str, step_number: int) -> str | None:
        """Return the id of the pause-time trace for a pending step (if any)."""
        for t in self._tracer.get_by_run(run_id):
            if t.step_number == step_number:
                return t.id
        return None

    def _updated_trace(self, task, run, step_number: int, *, model_input=None,
                       model_output=None, parsed_action=None, **tool_fields) -> TraceRecord:
        """Build a trace record that updates a step's existing trace in place.

        Reuses the pause-time record's id and model-interaction fields so the
        trace stream keeps exactly one record per step combining the
        assistant action with its observation.  ``None`` for the model fields
        means "preserve the existing value".
        """
        existing = next(
            (t for t in self._tracer.get_by_run(run.id) if t.step_number == step_number),
            None,
        )

        def _keep(value, key):
            if value is not None:
                return value
            return getattr(existing, key) if existing else None

        return TraceRecord(
            id=existing.id if existing else _new_id(),
            task_id=task.id,
            run_id=run.id,
            step_number=step_number,
            model_input=_keep(model_input, "model_input"),
            model_output=_keep(model_output, "model_output"),
            parsed_action=_keep(parsed_action, "parsed_action"),
            **tool_fields,
        )

    # ------------------------------------------------------- M4 decisions

    async def approve(
        self,
        approval_id: str,
        *,
        decided_by: str = "human",
        reason: str = "",
    ) -> RunResult:
        """Approve a pending request and continue the SAME Run synchronously.

        The decision is recorded **before** any execution happens, so a
        duplicate approve call can never execute the tool twice.
        """
        return await self._decide(
            approval_id,
            status=ApprovalStatus.APPROVED,
            decided_by=decided_by,
            reason=reason,
        )

    async def deny(
        self,
        approval_id: str,
        *,
        decided_by: str = "human",
        reason: str = "",
    ) -> RunResult:
        """Deny a pending request and continue the Run with a denial observation."""
        return await self._decide(
            approval_id,
            status=ApprovalStatus.DENIED,
            decided_by=decided_by,
            reason=reason,
        )

    async def _decide(
        self,
        approval_id: str,
        *,
        status: ApprovalStatus,
        decided_by: str,
        reason: str,
    ) -> RunResult:
        approval = self._approval_service.get(approval_id)

        # Duplicate decisions are refused before any other check so a second
        # approve/deny can never reach execution again (M4 invariant).
        if approval.status is not ApprovalStatus.PENDING:
            raise AlreadyDecidedError(approval.id, approval.status.value)

        run = self._run_service.get_run(approval.run_id)
        task = self._task_service.get(approval.task_id)

        # The Run must currently be paused on THIS approval.
        if run.status is not RunStatus.WAITING_FOR_APPROVAL:
            raise RunNotWaitingForApprovalError(run.id, run.status.value)

        # Record the decision first (atomic duplicate protection): any second
        # decision raises AlreadyDecidedError before anything executes.
        approval = self._approval_service.save_decision(
            approval_id, status=status, decided_by=decided_by, reason=reason,
        )

        self._emit(
            TelemetryEventType.APPROVAL_APPROVED
            if status is ApprovalStatus.APPROVED
            else TelemetryEventType.APPROVAL_DENIED,
            task_id=task.id, run_id=run.id, step_number=approval.step_number,
            success=status is ApprovalStatus.APPROVED,
            payload=ApprovalPayload(
                approval_id=approval.id,
                tool_name=approval.tool_name,
                reason=approval.decision_reason or reason,
                decision_by=decided_by,
            ).model_dump(),
        )

        # Un-pause the Run (Task stays RUNNING — see Run.wait_for_approval()).
        run.resume_running()
        self._run_service.save(run)
        self._emit(
            TelemetryEventType.RUN_RESUMED,
            task_id=task.id, run_id=run.id, success=True,
            payload=RunLifecyclePayload(
                reason="approval_decision", approval_id=approval.id,
            ).model_dump(),
        )

        logger.info(
            "Approval %s  approval_id=%s  run_id=%s  tool=%s",
            status.value.upper(), approval.id, run.id, approval.tool_name,
        )

        # Reconstruct the exact model context from durable state only.
        # The persisted memory snapshot is reused — never re-queried.
        retrieval = self._memory_service.get_retrieval(run.id)
        traces = self._tracer.get_by_run(run.id)
        messages = reconstruct_messages(
            goal=task.goal,
            tool_schemas=self._registry.schemas(),
            traces=traces,
            memory_items=[MemoryItem(**i) for i in retrieval.items] if retrieval else None,
            memory_context_text=retrieval.context_text if retrieval else None,
        )

        # M8 — approve/deny resume an EXISTING persisted Run; the Run already has
        # its routing decision persisted (selected_provider/selected_model/…).
        # Restore the RoutedModelProvider pin from the persisted Run BEFORE the
        # next model call — never reroute, never choose a new provider.
        await self._maybe_route(run, task, task.goal)

        if status is ApprovalStatus.APPROVED:
            await self._execute_approved_action(task, run, approval, messages)
        else:
            step = self._run_service.get_step(run.id, approval.step_number)
            action = ToolAction(tool=approval.tool_name, arguments=dict(approval.tool_arguments))
            await self._record_denial(
                task=task, run=run, step=step, step_number=approval.step_number,
                action=action,
                model_input_snapshot=None, model_output=None, parsed_dict=None,
                step_start=time.monotonic(), messages=messages,
                error_text="Human approval denied",
            )

        try:
            result = await self._execute_loop(
                task, run, task.goal,
                messages=messages,
                start_step=approval.step_number + 1,
            )
        except AgentRuntimeError as exc:
            steps_executed = getattr(exc, "_steps_executed", approval.step_number)
            result = self._handle_failure(task, run, steps_executed=steps_executed, error=str(exc))
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected engine error after %s  run_id=%s", status.value, run.id)
            result = self._handle_failure(
                task, run, steps_executed=approval.step_number,
                error=f"Unexpected runtime error: {exc}",
            )

        logger.info(
            "Run finished after %s  run_id=%s  status=%s",
            status.value, run.id, result.status,
        )
        return result

    async def _execute_approved_action(self, task, run, approval, messages) -> None:
        """Execute the EXACT persisted approved action through the executor.

        Human approval never bypasses validation or workspace safety — the
        ToolExecutor still validates arguments before the tool runs.
        """
        step = self._run_service.get_step(run.id, approval.step_number)

        self._emit(
            TelemetryEventType.TOOL_CALL_STARTED,
            task_id=task.id, run_id=run.id, step_number=approval.step_number,
            success=True,
            payload=ToolCallPayload(tool_name=approval.tool_name).model_dump(),
        )
        _corr_token = set_run_correlation(task.id, run.id, approval.step_number)
        try:
            started = time.monotonic()
            tool_exec_result = await self._executor.execute(
                tool_name=approval.tool_name,
                arguments=dict(approval.tool_arguments),
            )
        finally:
            reset_run_correlation(_corr_token)
        self._emit_tool_outcome(
            tool_exec_result, task_id=task.id, run_id=run.id,
            step_number=approval.step_number, wall_ms=_elapsed_ms(started),
        )
        obs = build_observation_from_result(tool_exec_result)
        messages.append(obs)

        step.tool_arguments = tool_exec_result.validated_arguments
        step.observation = obs.content
        step.tool_success = tool_exec_result.success
        step.tool_error = tool_exec_result.error
        step.tool_error_code = (
            tool_exec_result.error_code.value if tool_exec_result.error_code else None
        )
        self._run_service.save_step(step)

        # Update the pause-time trace in place (same id) so reconstruction of
        # this step yields exactly one assistant action + one observation.
        error_code_value = (
            tool_exec_result.error_code.value if tool_exec_result.error_code else None
        )
        self._tracer.save(self._updated_trace(
            task, run, approval.step_number,
            model_input=None, model_output=None, parsed_action=None,
            tool_name=tool_exec_result.tool_name,
            tool_arguments=tool_exec_result.validated_arguments,
            tool_result=tool_exec_result.output if tool_exec_result.success else None,
            tool_error=tool_exec_result.error,
            tool_error_code=error_code_value,
            tool_attempt_count=tool_exec_result.attempt_count,
            tool_total_latency_ms=tool_exec_result.total_latency_ms,
            tool_success=tool_exec_result.success,
            latency_ms=_elapsed_ms(started),
        ))
        logger.info(
            "Approved action executed  run_id=%s  tool=%s  success=%s",
            run.id, approval.tool_name, tool_exec_result.success,
        )

    async def _evaluate_approval(
        self, task, run, step_number: int, action: "ToolAction", goal: str,
    ) -> "ApprovalPolicyResult":
        """Evaluate the approval policy for a tool action.

        Falls back to ALLOW when no policy/service is configured (M3 parity).
        """
        if self._approval_policy is None:
            return ApprovalPolicyResult(
                outcome=PolicyOutcome.ALLOW,
                reason="approvals disabled",
                tool_name=action.tool,
                arguments=action.arguments,
                policy_name="disabled",
                risk_level="low",
            )
        context = ApprovalContext(
            task_id=task.id, run_id=run.id, step_number=step_number, goal=goal,
        )
        return await self._approval_policy.evaluate(
            tool_name=action.tool, arguments=action.arguments, context=context,
        )

    def _handle_failure(
        self, task: Task, run: Run, steps_executed: int, error: str,
        error_code: str | None = None,
    ) -> RunResult:
        run.fail(error=error)
        task.mark_failed()
        self._run_service.save(run)
        self._task_service.save(task)
        self._emit(
            TelemetryEventType.RUN_FAILED,
            task_id=task.id, run_id=run.id, success=False,
            error_code=error_code,
            payload=RunLifecyclePayload(
                status=RunStatus.FAILED.value,
                steps_executed=steps_executed,
                error_message=error,
                error_code=error_code,
            ).model_dump(),
        )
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

    # --------------------------------------------------------- M8 routing

    async def _maybe_route(self, run, task, goal: str) -> None:
        """Route once per Run (new) or re-validate the pinned provider (resume).

        Persisted on the Run so resume reuses the same provider/model — never
        reroutes.  Pinned-provider unavailability is raised explicitly so a
        resumed Run fails loudly instead of silently switching providers.
        """
        routable = getattr(self._provider, "begin_run", None)
        if not callable(routable):
            return  # plain ModelProvider — no routing (e.g. scripted tests)
        try:
            decision = await routable(
                run,
                task=task,
                goal=goal,
                requires_tools=bool(self._registry.schemas()),
                approval_sensitive=self._approval_policy is not None,
                memory_enabled=not isinstance(self._memory_provider, NullMemoryProvider),
            )
        except Exception as exc:  # noqa: BLE001 — controlled routing failure
            from app.routing.errors import PinnedProviderUnavailableError

            if isinstance(exc, PinnedProviderUnavailableError):
                raise
            raise ModelExecutionError(f"Model routing failed: {exc}", cause=exc) from exc
        run.selected_provider = decision.provider_name
        run.selected_model = decision.model_name
        run.routing_policy = decision.policy
        run.routing_reason = decision.reason
        run.routing_metadata = decision.metadata
        self._run_service.save(run)

    # --------------------------------------------------------- M3 memory

    async def _retrieve_memory(
        self, task: Task, run: Run, goal: str
    ) -> MemoryRetrievalRecord | None:
        """Retrieve long-term memory for a new Run and persist a snapshot.

        Returns the persisted snapshot (or ``None`` if memory is unavailable
        in configuration).  Failures are captured in the record (``success``
        / ``warning``) — they never propagate, so a missing Munin does not
        fail the Run.
        """
        provider = self._memory_provider
        namespace = settings.munin_namespace
        limit = settings.memory_retrieval_limit
        started = time.monotonic()
        provider_name = type(provider).__name__

        self._emit(
            TelemetryEventType.MEMORY_RETRIEVAL_STARTED,
            task_id=task.id, run_id=run.id, success=True,
            payload=MemoryPayload(memory_provider=provider_name, namespace=namespace).model_dump(),
        )
        try:
            result = await provider.retrieve(
                query=goal, namespace=namespace, limit=limit,
            )
        except Exception as exc:  # noqa: BLE001 — never let memory crash the run
            self._emit(
                TelemetryEventType.MEMORY_RETRIEVAL_FAILED,
                task_id=task.id, run_id=run.id, success=False,
                duration_ms=_elapsed_ms(started),
                error_code="MEMORY_PROVIDER_ERROR",
                payload=MemoryPayload(
                    memory_provider=provider_name, namespace=namespace,
                    error_message=repr(exc)[:500],
                ).model_dump(),
            )
            result = MemoryRetrievalResult(
                query=goal, namespace=namespace, provider="none",
                success=False, items=[],
                error=f"Memory provider raised: {exc!r}",
            )
            retrieval_raised = True
        else:
            retrieval_raised = False

        latency = _elapsed_ms(started)
        if not retrieval_raised:
            if result.success:
                self._emit(
                    TelemetryEventType.MEMORY_RETRIEVAL_COMPLETED,
                    task_id=task.id, run_id=run.id, success=True,
                    duration_ms=latency,
                    payload=MemoryPayload(
                        memory_provider=result.provider or provider_name,
                        namespace=namespace,
                        item_count=result.item_count,
                    ).model_dump(),
                )
            else:
                self._emit(
                    TelemetryEventType.MEMORY_RETRIEVAL_FAILED,
                    task_id=task.id, run_id=run.id, success=False,
                    duration_ms=latency,
                    error_code="MEMORY_RETRIEVAL_FAILED",
                    payload=MemoryPayload(
                        memory_provider=result.provider or provider_name,
                        namespace=namespace,
                        item_count=result.item_count,
                        error_message=(result.error or "")[:500] or None,
                    ).model_dump(),
                )
        record = MemoryRetrievalRecord(
            run_id=run.id,
            query=goal,
            namespace=namespace,
            provider=str(provider_kind(provider)),
            success=result.success,
            item_count=result.item_count,
            context_text=result.context_text,
            items=[i.model_dump() for i in result.items],
            error=result.error,
            warning=result.warning
            or (None if result.success else "memory provider unavailable — running without memory"),
        )
        self._memory_service.save_retrieval(record)
        logger.info(
            "Memory retrieved  run_id=%s  provider=%s  items=%d  success=%s  latency=%.0fms",
            run.id, record.provider, record.item_count, record.success, latency,
        )
        # Return the provider result (with live MemoryItem objects) so the
        # caller can inject the real items — not the JSON snapshot.
        return result

    async def _record_completion_event(
        self, task: Task, run: Run, goal: str, result_text: str
    ) -> None:
        """Emit a ``task_completed`` event to the memory layer.

        Write failures are recorded as warnings and never change the Run's
        terminal COMPLETED status.
        """
        event = MemoryEvent(
            role="assistant",
            content=(
                f"Task completed. Goal: {goal!r}. Final result: {result_text!r}."
            ),
            metadata={
                "task_id": task.id,
                "run_id": run.id,
                "goal": goal,
                "final_result": result_text,
            },
        )
        started = time.monotonic()
        provider = self._memory_provider
        provider_name = type(provider).__name__
        self._emit(
            TelemetryEventType.MEMORY_WRITE_STARTED,
            task_id=task.id, run_id=run.id, success=True,
            payload=MemoryPayload(memory_provider=provider_name, event_role=event.role).model_dump(),
        )
        try:
            write_result = await provider.record_event(event)
        except Exception as exc:  # noqa: BLE001 — memory write failures are not fatal
            self._emit(
                TelemetryEventType.MEMORY_WRITE_FAILED,
                task_id=task.id, run_id=run.id, success=False,
                duration_ms=_elapsed_ms(started),
                error_code="MEMORY_PROVIDER_ERROR",
                payload=MemoryPayload(
                    memory_provider=provider_name, event_role=event.role,
                    error_message=repr(exc)[:500],
                ).model_dump(),
            )
            write_result = MemoryWriteResult(
                provider="none", success=False,
                error=f"Memory provider raised: {exc!r}",
            )
            write_raised = True
        else:
            write_raised = False

        if write_raised:
            pass  # failure event already emitted in the exception path
        elif write_result.success:
            self._emit(
                TelemetryEventType.MEMORY_WRITE_COMPLETED,
                task_id=task.id, run_id=run.id, success=True,
                duration_ms=_elapsed_ms(started),
                payload=MemoryPayload(
                    memory_provider=write_result.provider or provider_name,
                    event_role=event.role,
                ).model_dump(),
            )
        else:
            self._emit(
                TelemetryEventType.MEMORY_WRITE_FAILED,
                task_id=task.id, run_id=run.id, success=False,
                duration_ms=_elapsed_ms(started),
                error_code="MEMORY_WRITE_FAILED",
                payload=MemoryPayload(
                    memory_provider=write_result.provider or provider_name,
                    event_role=event.role,
                    error_message=(write_result.error or "")[:500] or None,
                ).model_dump(),
            )

        record = MemoryWriteRecord(
            run_id=run.id,
            provider=str(provider_kind(provider)),
            success=write_result.success,
            event_id=write_result.event_id,
            event_role="assistant",
            event_content=event.content,
            metadata=event.metadata,
            written_at=write_result.written_at,
            error=write_result.error,
            latency_ms=_elapsed_ms(started),
        )
        self._memory_service.save_write(record)
        if not write_result.success:
            logger.warning(
                "Memory write failed (task still COMPLETED)  run_id=%s  error=%s",
                run.id, write_result.error,
            )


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
