"""EvaluationRunner — repeatable benchmark suites against the Huginn runtime (M6).

Responsibilities:

* validate + hash a suite file **before** executing anything
* execute every case × repetition through the NORMAL runtime path
  (``AppContext.build_engine`` → ``AgentEngine``) — no benchmark branches
  inside the engine, only dependency injection here
* isolate each execution: own Task, own Run, own temporary workspace,
  memory forced OFF unless a case explicitly tests memory (no live Munin
  pollution)
* automate approval decisions *through the real approval flow*
  (``engine.approve`` / ``engine.deny``)
* support simulated-interruption resume cases via ``engine.resume``
* derive verdicts from M5 telemetry via deterministic evaluators
* persist everything and aggregate a summary

Failure isolation: one case crashing (including infrastructure errors like
missing tools in a script) records an INFRASTRUCTURE-failed execution and
the suite continues.  Only a failure of the evaluation machinery itself
(e.g. the database being unusable) marks the whole evaluation run FAILED.

Scoring semantics are documented in ``app.evaluation.models``: score =
passed required checks / total required checks; success requires all
required checks to pass.  Criteria flagged ``required=False`` are reported
with evidence but do not affect success.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from app.config import Settings, settings
from app.evaluation.evaluators import (
    EvaluationContext,
    derive_failure_category,
    evaluate_case,
)
from app.evaluation.models import (
    BenchmarkCase,
    CaseExecution,
    CheckResult,
    EvaluationRunRecord,
    EvaluationStatus,
    ExecutionMode,
    FailureCategory,
)
from app.evaluation.metrics import build_summary, compute_execution_metrics
from app.evaluation.providers import ScriptedMemoryProvider, ScriptedModelProvider
from app.evaluation.suite import git_commit, load_suite, resolve_suite_path
from app.memory.null import NullMemoryProvider
from app.runtime.limits import DEFAULT_LIMITS, RuntimeLimits
from app.tasks.models import RunStatus

logger = logging.getLogger("huginn.evaluation")


class EvaluationRunner:
    """Runs benchmark suites through the normal Huginn runtime."""

    def __init__(
        self,
        repository,
        context_factory: Optional[Callable[[], Any]] = None,
        app_settings: Optional[Settings] = None,
    ) -> None:
        self._repository = repository
        self._context_factory = context_factory or self._default_context_factory
        self._settings = app_settings or settings
        # One runtime context per runner instance. A new process constructs a
        # new runner (→ new context), so restart continuity comes from the
        # durable database, not from process state.
        self._cached_context: Any = None

    @staticmethod
    def _default_context_factory():
        from app.persistence.context import build_app_context

        return build_app_context()

    def _context(self):
        """Return (lazily creating) the runtime context for this runner."""
        if self._cached_context is None:
            self._cached_context = self._context_factory()
        return self._cached_context

    @staticmethod
    def _default_context_factory():
        from app.persistence.context import build_app_context

        return build_app_context()

    # ------------------------------------------------------------------ API

    async def run_suite_file(self, suite_ref: str, repetitions: int = 1) -> str:
        """Validate and execute a suite; returns the persisted evaluation id."""
        path = resolve_suite_path(suite_ref)
        manifest, digest = load_suite(path)   # raises SuiteValidationError first

        if repetitions < 1:
            from app.evaluation.suite import SuiteValidationError

            raise SuiteValidationError("repetitions must be >= 1")

        record = EvaluationRunRecord(
            suite_id=manifest.id,
            suite_version=manifest.version,
            suite_hash=digest,
            git_commit=git_commit(),
            status=EvaluationStatus.RUNNING,
            repetitions=repetitions,
            config=self._capture_config(manifest, repetitions),
        )
        self._repository.create_evaluation_run(record)

        ctx = self._context()
        started = time.monotonic()

        executions: list[tuple[CaseExecution, list]] = []
        try:
            for case in manifest.cases:
                for repetition in range(1, repetitions + 1):
                    execution = await self._execute_case(ctx, record.id, case, repetition)
                    self._repository.save_case_execution(execution)
                    events = (
                        ctx.telemetry_service.list_by_run(execution.run_id)
                        if execution.run_id
                        else []
                    )
                    executions.append((execution, events))
                    logger.info(
                        "eval case done  suite=%s  case=%s  rep=%d  success=%s  score=%.2f",
                        manifest.id, case.id, repetition,
                        execution.success, execution.score,
                    )
        except Exception as exc:  # noqa: BLE001 — evaluation machinery failure
            logger.exception("Evaluation %s FAILED", record.id)
            self._repository.finish_evaluation_run(
                record.id,
                status=EvaluationStatus.FAILED,
                error=f"Evaluation infrastructure failure: {exc!r}",
            )
            raise

        self._repository.finish_evaluation_run(
            record.id,
            status=EvaluationStatus.COMPLETED,
            finished_at=datetime.now(tz=timezone.utc),
        )
        logger.info(
            "Evaluation %s completed  cases=%d  executions=%d  took %.1fs",
            record.id, len(manifest.cases), len(executions),
            time.monotonic() - started,
        )
        return record.id

    def get_summary(self, evaluation_run_id: str):
        """Rebuild the deterministic summary from persisted rows."""
        record = self._repository.get_evaluation_run(evaluation_run_id)
        rows = self._repository.list_case_executions(evaluation_run_id)
        ctx = self._context() if any(r.run_id for r in rows) else None
        pairs = [
            (r, ctx.telemetry_service.list_by_run(r.run_id) if (ctx and r.run_id) else [])
            for r in rows
        ]
        return build_summary(record, pairs)

    def get_results(self, evaluation_run_id: str) -> list[CaseExecution]:
        return self._repository.list_case_executions(evaluation_run_id)

    def get_record(self, evaluation_run_id: str) -> EvaluationRunRecord:
        return self._repository.get_evaluation_run(evaluation_run_id)

    def list_runs(self) -> list[EvaluationRunRecord]:
        return self._repository.list_evaluation_runs()

    # -------------------------------------------------------------- private

    def _capture_config(self, manifest, repetitions: int) -> dict[str, Any]:
        s = self._settings
        return {
            "model_provider_class": (
                "ScriptedModelProvider"
                if all(c.mode is ExecutionMode.SCRIPTED for c in manifest.cases)
                else "OpenAICompatibleProvider"
            ),
            "model_name": s.model_name,
            "temperature": None,  # provider does not expose one; explicit unknown
            "max_steps": s.max_steps,
            "tool_timeout_seconds": s.tool_timeout_seconds,
            "memory_provider_requested": s.memory_provider,
            "memory_provider_used_in_eval": "none (forced Null unless case tests memory)",
            "approvals_enabled": s.approvals_enabled,
            "repetitions": repetitions,
            "database_url_configured": True,
            "routing_policy": getattr(s, "routing_policy", "static") or "static",
        }

    def _build_provider(self, case: BenchmarkCase):
        """Model boundary for one execution (§37): scripted or live."""
        if case.mode is ExecutionMode.SCRIPTED:
            return ScriptedModelProvider(case.script or [])
        from app.models.openai_compatible import OpenAICompatibleProvider

        return OpenAICompatibleProvider()

    async def _execute_case(
        self,
        ctx,
        evaluation_run_id: str,
        case: BenchmarkCase,
        repetition: int,
    ) -> CaseExecution:
        execution = CaseExecution(
            evaluation_run_id=evaluation_run_id,
            case_id=case.id,
            repetition=repetition,
            mode=case.mode,
        )
        started_mono = time.monotonic()

        workspace = None
        try:
            workspace = _prepare_workspace(case)

            provider = self._build_provider(case)
            memory_provider = (
                ScriptedMemoryProvider(case.memory_items)
                if case.memory_items is not None
                else NullMemoryProvider()          # never touch live Munin
            )

            max_steps = case.max_steps or self._settings.max_steps or DEFAULT_LIMITS.max_steps
            run_limits = RuntimeLimits(
                max_steps=max_steps,
                model_timeout_seconds=(
                    case.timeout_seconds or DEFAULT_LIMITS.model_timeout_seconds
                ),
                tool_timeout_seconds=(
                    case.timeout_seconds or DEFAULT_LIMITS.tool_timeout_seconds
                ),
            )

            engine = await self._build_engine(
                ctx, provider, run_limits, workspace, memory_provider,
            )
            task = ctx.task_service.create(goal=case.goal)
            execution.task_id = task.id

            if case.resume_after_steps is not None:
                result = await self._run_with_resume(
                    ctx, engine, case, task, run_limits, workspace, memory_provider, provider,
                )
            else:
                result = await engine.run(task_id=task.id, goal=case.goal)
                result = await self._settle_approvals(engine, case, result)

            execution.run_id = result.run_id
            await self._finalise(execution, case, ctx, result, started_mono, max_steps)
            return execution

        except Exception as exc:  # noqa: BLE001 — case isolation (§46)
            logger.warning(
                "case infrastructure failure  case=%s  rep=%d  error=%r",
                case.id, repetition, exc,
            )
            execution.finished_at = datetime.now(tz=timezone.utc)
            execution.duration_ms = (time.monotonic() - started_mono) * 1000.0
            execution.success = False
            execution.score = 0.0
            execution.failure_category = FailureCategory.INFRASTRUCTURE
            execution.failure_reason = f"Infrastructure failure: {exc!r}"[:2000]
            return execution
        finally:
            if workspace is not None:
                _cleanup_workspace(workspace)

    async def _build_engine(self, ctx, provider, limits, workspace, memory_provider):
        """Build the engine through the normal runtime path.

        Uses ``abuild_engine`` so configured MCP servers (M7) are attached
        automatically — MCP tools become ordinary registry tools and no
        benchmark- or MCP-specific branches exist in the engine (§37/§53).
        """
        return await ctx.abuild_engine(
            provider, limits=limits,
            memory_provider=memory_provider, workspace_path=workspace,
        )

    async def _run_with_resume(
        self, ctx, engine, case: BenchmarkCase, task, run_limits, workspace,
        memory_provider, provider,
    ):
        """Simulated-interruption flow: run → crash → NEW engine → resume."""
        interrupt_limits = RuntimeLimits(
            max_steps=run_limits.max_steps,
            model_timeout_seconds=run_limits.model_timeout_seconds,
            tool_timeout_seconds=run_limits.tool_timeout_seconds,
            stop_after_steps=case.resume_after_steps,
        )
        crash_engine = await self._build_engine(
            ctx, provider, interrupt_limits, workspace, memory_provider,
        )
        try:
            await crash_engine.run(task_id=task.id, goal=case.goal)
            raise RuntimeError(
                "resume case did not interrupt — check resume_after_steps vs script length"
            )
        except KeyboardInterrupt:
            pass  # expected simulated interruption

        runs = ctx.run_service.list_runs_for_task(task.id)
        run_id = runs[-1].id
        fresh_engine = await self._build_engine(
            ctx, provider, run_limits, workspace, memory_provider,
        )
        result = await fresh_engine.resume(run_id)
        return await self._settle_approvals(fresh_engine, case, result)

    async def _settle_approvals(self, engine, case: BenchmarkCase, result):
        """Drive WAITING_FOR_APPROVAL through the REAL approval flow (§48).

        The scripted ``approval_decision`` is benchmark orchestration input;
        the actual gate mechanics (persistence, duplicate protection, exact-
        action authorization) are fully exercised.
        """
        guard = 0
        while (
            result.status is RunStatus.WAITING_FOR_APPROVAL
            and case.approval_decision
            and result.approval_request_id
            and guard < 5
        ):
            guard += 1
            if case.approval_decision == "approve":
                result = await engine.approve(
                    result.approval_request_id, decided_by="benchmark",
                )
            else:
                result = await engine.deny(
                    result.approval_request_id, decided_by="benchmark",
                    reason="benchmark denial scenario",
                )
        return result

    async def _finalise(
        self, execution: CaseExecution, case: BenchmarkCase, ctx, result,
        started_mono: float, max_steps: int,
    ) -> None:
        events = ctx.telemetry_service.list_by_run(result.run_id)
        metrics = None
        if events:
            from app.telemetry.metrics import compute_run_metrics

            metrics = compute_run_metrics(events)
        retrieval = ctx.memory_service.get_retrieval(result.run_id)

        eval_ctx = EvaluationContext(
            case=case,
            result=result,
            events=events,
            metrics=metrics,
            memory_retrieval=retrieval,
        )
        checks: list[CheckResult] = evaluate_case(case, eval_ctx)

        # Required-vs-informational semantics (documented in models.py): if a
        # case marks nothing required, ALL checks are treated as required.
        required_checks = [c for c in checks if c.required] or checks
        passed_required = sum(1 for c in required_checks if c.passed)
        score = passed_required / len(required_checks) if required_checks else 1.0
        success = all(c.passed for c in required_checks)

        execution.finished_at = datetime.now(tz=timezone.utc)
        execution.duration_ms = (time.monotonic() - started_mono) * 1000.0
        execution.success = success
        execution.score = round(score, 6)
        execution.steps_executed = (
            metrics.step_count if metrics else result.steps_executed
        )
        execution.allowed_tools = list(case.allowed_tools) if case.allowed_tools else None

        # M8 — capture routing provenance from the persisted Run so benchmark
        # evidence is attributable to a specific provider/model/policy.
        run = ctx.run_service.get_run(result.run_id)
        execution.routing_policy = run.routing_policy
        execution.selected_provider = run.selected_provider
        execution.selected_model = run.selected_model
        execution.routing_reason = run.routing_reason
        execution.routing_category = case.tags[0] if case.tags else None

        if not success:
            execution.failure_category = derive_failure_category(eval_ctx, checks)
            failed_messages = [
                f"{c.evaluator_type.value}: {c.message}"
                for c in checks
                if c.required and not c.passed
            ]
            base = "; ".join(failed_messages) or "required checks failed"
            extra = ""
            if result.status is RunStatus.FAILED and result.error:
                extra = f" | run error: {result.error[:500]}"
            elif result.status is RunStatus.WAITING_FOR_APPROVAL:
                extra = " | run left WAITING_FOR_APPROVAL (no scripted decision)"
            execution.failure_reason = f"{base}{extra}"[:2000]

        execution.checks = checks


# ---------------------------------------------------------------------------
# Workspace isolation helpers
# ---------------------------------------------------------------------------


def _prepare_workspace(case: BenchmarkCase) -> Path:
    """Materialise a fresh temporary workspace for this execution."""
    import shutil
    import tempfile

    workspace = Path(tempfile.mkdtemp(prefix=f"huginn-eval-{case.id}-"))
    for name, content in case.workspace_files.items():
        target = (workspace / name).resolve()
        resolved_root = workspace.resolve()
        if not str(target).startswith(str(resolved_root)):
            raise ValueError(f"workspace_files entry escapes workspace: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return workspace


def _cleanup_workspace(workspace: Path) -> None:
    import shutil

    shutil.rmtree(workspace, ignore_errors=True)
