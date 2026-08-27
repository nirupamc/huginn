"""FastAPI route definitions for Huginn — M4 update.

M2 added durable execution endpoints backed by ``AppContext`` (SQLite).
M3 exposed memory integration state per run.
M4 adds human approval gates: list/get approval requests and POST explicit
approve/deny decisions, which continue the paused Run synchronously.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.approvals.errors import (
    AlreadyDecidedError,
    ApprovalNotFoundError,
    ApprovalRequiredError,
    RunNotWaitingForApprovalError,
)
from app.config import settings
from app.persistence.context import AppContext, build_app_context
from app.runtime.errors import ResumeNotAllowedError
from app.runtime.result import RunResult
from app.runs.service import RunNotFoundError
from app.tasks.models import CreateTaskRequest, Run, Step, TaskResponse
from app.tasks.service import TaskNotFoundError

logger = logging.getLogger(__name__)

router = APIRouter()

# Lazily-built process-wide durable context (SQLite by default).
_app_context: AppContext | None = None


def get_app_context() -> AppContext:
    """Return the process-wide durable application context."""
    global _app_context
    if _app_context is None:
        _app_context = build_app_context()
    return _app_context


def _build_engine():
    """Construct an AgentEngine wired to the durable application context."""
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.runtime.limits import DEFAULT_LIMITS

    ctx = get_app_context()
    return ctx.build_engine(OpenAICompatibleProvider(), limits=DEFAULT_LIMITS)


def _raise_not_found(exc: Exception, message: str) -> None:
    raise HTTPException(status_code=404, detail=message) from exc


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@router.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name}


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


@router.post(
    "/tasks",
    status_code=status.HTTP_201_CREATED,
    response_model=TaskResponse,
    tags=["tasks"],
)
async def create_task(request: CreateTaskRequest) -> TaskResponse:
    task = get_app_context().task_service.create(goal=request.goal)
    logger.info("Task created: id=%s goal=%r", task.id, task.goal)
    return TaskResponse.from_task(task)


@router.get("/tasks/{task_id}", response_model=TaskResponse, tags=["tasks"])
async def get_task(task_id: str) -> TaskResponse:
    try:
        task = get_app_context().task_service.get(task_id)
    except TaskNotFoundError as exc:
        _raise_not_found(exc, f"Task not found: {task_id}")
    return TaskResponse.from_task(task)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


@router.post(
    "/tasks/{task_id}/run",
    response_model=RunResult,
    tags=["execution"],
    status_code=status.HTTP_200_OK,
)
async def run_task(task_id: str) -> RunResult:
    try:
        task = get_app_context().task_service.get(task_id)
    except TaskNotFoundError as exc:
        _raise_not_found(exc, f"Task not found: {task_id}")

    engine = _build_engine()
    return await engine.run(task_id=task_id, goal=task.goal)


@router.post(
    "/runs/{run_id}/resume",
    response_model=RunResult,
    tags=["execution"],
    status_code=status.HTTP_200_OK,
)
async def resume_run(run_id: str) -> RunResult:
    engine = _build_engine()
    try:
        return await engine.resume(run_id)
    except RunNotFoundError as exc:
        _raise_not_found(exc, f"Run not found: {run_id}")
    except ApprovalRequiredError as exc:
        # M4: a paused run may only be unblocked by an explicit decision.
        raise HTTPException(
            status_code=409,
            detail={
                "message": str(exc),
                "approval_id": exc.approval_id,
            },
        ) from exc
    except ResumeNotAllowedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/tasks/{task_id}/runs", response_model=list[dict[str, Any]], tags=["execution"])
async def list_runs(task_id: str) -> list[dict[str, Any]]:
    try:
        get_app_context().task_service.get(task_id)
    except TaskNotFoundError as exc:
        _raise_not_found(exc, f"Task not found: {task_id}")
    return [_run_to_dict(r) for r in get_app_context().run_service.list_runs_for_task(task_id)]


@router.get("/runs/{run_id}", response_model=dict[str, Any], tags=["execution"])
async def get_run(run_id: str) -> dict[str, Any]:
    try:
        run = get_app_context().run_service.get_run(run_id)
    except RunNotFoundError as exc:
        _raise_not_found(exc, f"Run not found: {run_id}")
    return _run_to_dict(run)


@router.get("/runs/{run_id}/steps", response_model=list[dict[str, Any]], tags=["execution"])
async def list_steps(run_id: str) -> list[dict[str, Any]]:
    try:
        steps = get_app_context().run_service.get_steps(run_id)
    except RunNotFoundError as exc:
        _raise_not_found(exc, f"Run not found: {run_id}")
    return [_step_to_dict(s) for s in steps]


@router.get("/runs/{run_id}/traces", response_model=list[dict[str, Any]], tags=["execution"])
async def list_traces(run_id: str) -> list[dict[str, Any]]:
    try:
        get_app_context().run_service.get_run(run_id)
    except RunNotFoundError as exc:
        _raise_not_found(exc, f"Run not found: {run_id}")
    return [r.model_dump() for r in get_app_context().tracer.get_by_run(run_id)]


@router.get("/runs/{run_id}/memory", response_model=list[dict[str, Any]], tags=["execution"])
async def list_memory_events(run_id: str) -> list[dict[str, Any]]:
    """M3 — completion events written to (and acknowledged by) the memory layer."""
    try:
        get_app_context().run_service.get_run(run_id)
    except RunNotFoundError as exc:
        _raise_not_found(exc, f"Run not found: {run_id}")

    records = get_app_context().memory_service.list_writes(run_id)
    return [
        {
            "provider": r.provider,
            "success": r.success,
            "event_id": r.event_id,
            "event_role": r.event_role,
            "written_at": r.written_at.isoformat() if r.written_at else None,
            "error": r.error,
            "latency_ms": r.latency_ms,
        }
        for r in records
    ]


# ---------------------------------------------------------------------------
# Approvals (M4)
# ---------------------------------------------------------------------------


class DecisionRequest(BaseModel):
    """Optional payload for approve/deny endpoints."""

    reason: str = Field(default="", description="Optional human decision note")


def _approval_to_dict(a) -> dict[str, Any]:
    return {
        "id": a.id,
        "task_id": a.task_id,
        "run_id": a.run_id,
        "step_number": a.step_number,
        "tool_name": a.tool_name,
        "tool_arguments": a.tool_arguments,
        "reason": a.reason,
        "status": a.status.value,
        "policy_name": a.policy_name,
        "risk_level": a.risk_level,
        "tool_description": a.tool_description,
        "decision_reason": a.decision_reason,
        "created_at": a.created_at.isoformat() if a.created_at else None,
        "decided_at": a.decided_at.isoformat() if a.decided_at else None,
    }


@router.get(
    "/runs/{run_id}/approvals",
    response_model=list[dict[str, Any]],
    tags=["approvals"],
)
async def list_run_approvals(run_id: str) -> list[dict[str, Any]]:
    try:
        get_app_context().run_service.get_run(run_id)
    except RunNotFoundError as exc:
        _raise_not_found(exc, f"Run not found: {run_id}")
    approvals = get_app_context().approval_service.list_by_run(run_id)
    return [_approval_to_dict(a) for a in approvals]


@router.get("/approvals/{approval_id}", response_model=dict[str, Any], tags=["approvals"])
async def get_approval(approval_id: str) -> dict[str, Any]:
    try:
        approval = get_app_context().approval_service.get(approval_id)
    except ApprovalNotFoundError as exc:
        _raise_not_found(exc, f"Approval request not found: {approval_id}")
    return _approval_to_dict(approval)


async def _decide_approval(approval_id: str, approved: bool, body: DecisionRequest | None) -> RunResult:
    engine = _build_engine()
    try:
        if approved:
            return await engine.approve(
                approval_id, decided_by="api", reason=body.reason if body else "",
            )
        return await engine.deny(
            approval_id, decided_by="api", reason=body.reason if body else "",
        )
    except ApprovalNotFoundError as exc:
        _raise_not_found(exc, f"Approval request not found: {approval_id}")
    except AlreadyDecidedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunNotWaitingForApprovalError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/approvals/{approval_id}/approve",
    response_model=RunResult,
    tags=["approvals"],
)
async def approve_request(approval_id: str, body: DecisionRequest | None = None) -> RunResult:
    """Record an approval and continue the paused Run synchronously."""
    return await _decide_approval(approval_id, True, body)


@router.post(
    "/approvals/{approval_id}/deny",
    response_model=RunResult,
    tags=["approvals"],
)
async def deny_request(approval_id: str, body: DecisionRequest | None = None) -> RunResult:
    """Record a denial and continue the Run with a denial observation."""
    return await _decide_approval(approval_id, False, body)


# ---------------------------------------------------------------------------
# Observability (M5)
# ---------------------------------------------------------------------------


def _event_to_dict(e) -> dict[str, Any]:
    return {
        "id": e.id,
        "task_id": e.task_id,
        "run_id": e.run_id,
        "step_number": e.step_number,
        "sequence": e.sequence,
        "event_type": e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type),
        "timestamp": e.timestamp.isoformat() if e.timestamp else None,
        "duration_ms": e.duration_ms,
        "success": e.success,
        "error_code": e.error_code,
        "payload": e.payload,
    }


@router.get("/runs/{run_id}/timeline", response_model=list[dict[str, Any]], tags=["observability"])
async def get_run_timeline(run_id: str, event_type: str | None = None) -> list[dict[str, Any]]:
    """Ordered telemetry timeline for a Run (additive to /runs/{id}/traces)."""
    try:
        get_app_context().run_service.get_run(run_id)
    except RunNotFoundError as exc:
        _raise_not_found(exc, f"Run not found: {run_id}")
    events = get_app_context().telemetry_service.list_by_run(run_id)
    if event_type:
        wanted = event_type.upper()
        events = [
            e for e in events
            if (e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type)) == wanted
        ]
    return [_event_to_dict(e) for e in events]


@router.get("/runs/{run_id}/metrics", response_model=dict[str, Any], tags=["observability"])
async def get_run_metrics(run_id: str) -> dict[str, Any]:
    """Aggregate RunMetrics computed from the durable telemetry timeline."""
    try:
        get_app_context().run_service.get_run(run_id)
    except RunNotFoundError as exc:
        _raise_not_found(exc, f"Run not found: {run_id}")
    events = get_app_context().telemetry_service.list_by_run(run_id)
    from app.telemetry.metrics import compute_run_metrics

    metrics = compute_run_metrics(events) if events else None
    if metrics is None:
        # A run with no telemetry (e.g. created before M5) still answers with
        # an explicit empty-metrics shape rather than 404 on existing runs.
        from app.telemetry.metrics import RunMetrics

        run = get_app_context().run_service.get_run(run_id)
        metrics = RunMetrics(run_id=run.id, task_id=run.task_id)
    return metrics.model_dump()


# ---------------------------------------------------------------------------
# Evaluations (M6)
# ---------------------------------------------------------------------------


def _get_evaluation_runner():
    """EvaluationRunner bound to the process-wide durable context."""
    from app.evaluation.runner import EvaluationRunner
    from app.persistence.repositories.sqlite_evaluation import SqliteEvaluationRepository

    ctx = get_app_context()
    return EvaluationRunner(
        SqliteEvaluationRepository(ctx.database),
        context_factory=lambda: ctx,
    )


def _evaluation_summary_dict(summary) -> dict[str, Any]:
    return {
        "evaluation_run_id": summary.evaluation_run_id,
        "suite_id": summary.suite_id,
        "suite_version": summary.suite_version,
        "case_count": summary.case_count,
        "execution_count": summary.execution_count,
        "success_count": summary.success_count,
        "failure_count": summary.failure_count,
        "success_rate": summary.success_rate,
        "average_score": summary.average_score,
        "average_steps": summary.average_steps,
        "average_latency_ms": summary.average_latency_ms,
        "median_latency_ms": summary.median_latency_ms,
        "p95_latency_ms": summary.p95_latency_ms,
        "average_model_latency_ms": summary.average_model_latency_ms,
        "average_tool_latency_ms": summary.average_tool_latency_ms,
        "average_input_tokens": summary.average_input_tokens,
        "average_output_tokens": summary.average_output_tokens,
        "average_total_tokens": summary.average_total_tokens,
        "token_reporting_executions": summary.token_reporting_executions,
        "invalid_tool_call_count": summary.invalid_tool_call_count,
        "invalid_tool_call_rate": summary.invalid_tool_call_rate,
        "tool_call_count": summary.tool_call_count,
        "tool_retry_count": summary.tool_retry_count,
        "retry_frequency": summary.retry_frequency,
        "approval_request_count": summary.approval_request_count,
        "memory_retrieval_count": summary.memory_retrieval_count,
        "tool_selection_accuracy": summary.tool_selection_accuracy,
        "case_reliability": [r.model_dump() for r in summary.case_reliability],
    }


def _evaluation_run_dict(record) -> dict[str, Any]:
    return {
        "id": record.id,
        "suite_id": record.suite_id,
        "suite_version": record.suite_version,
        "suite_hash": record.suite_hash,
        "git_commit": record.git_commit,
        "started_at": record.started_at.isoformat() if record.started_at else None,
        "finished_at": record.finished_at.isoformat() if record.finished_at else None,
        "status": record.status.value,
        "repetitions": record.repetitions,
        "config": record.config,
        "error": record.error,
    }


def _case_execution_dict(execution) -> dict[str, Any]:
    return {
        "id": execution.id,
        "evaluation_run_id": execution.evaluation_run_id,
        "case_id": execution.case_id,
        "repetition": execution.repetition,
        "mode": execution.mode.value,
        "task_id": execution.task_id,
        "run_id": execution.run_id,
        "started_at": execution.started_at.isoformat() if execution.started_at else None,
        "finished_at": execution.finished_at.isoformat() if execution.finished_at else None,
        "duration_ms": execution.duration_ms,
        "success": execution.success,
        "score": execution.score,
        "failure_category": (
            execution.failure_category.value if execution.failure_category else None
        ),
        "failure_reason": execution.failure_reason,
        "steps_executed": execution.steps_executed,
        "allowed_tools": execution.allowed_tools,
        "checks": [
            {
                "evaluator_type": c.evaluator_type.value,
                "passed": c.passed,
                "required": c.required,
                "expected": c.expected,
                "actual": c.actual,
                "message": c.message,
            }
            for c in execution.checks
        ],
    }


class CreateEvaluationRequest(BaseModel):
    """POST /evaluations payload (synchronous execution)."""

    suite: str = Field(description="Suite file path or suite id, e.g. 'huginn-core-v1'")
    repetitions: int = Field(default=1, ge=1, description="Executions per case")


@router.post("/evaluations", status_code=status.HTTP_201_CREATED, tags=["evaluations"])
async def create_evaluation(body: CreateEvaluationRequest) -> dict[str, Any]:
    """Validate and execute a benchmark suite synchronously."""
    from app.evaluation.suite import SuiteValidationError

    runner = _get_evaluation_runner()
    try:
        evaluation_run_id = await runner.run_suite_file(
            body.suite, repetitions=body.repetitions,
        )
    except SuiteValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — infrastructure failure of the run
        logger.exception("Evaluation infrastructure failure")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc

    return _evaluation_run_dict(runner.get_record(evaluation_run_id))


@router.get("/evaluations", response_model=list[dict[str, Any]], tags=["evaluations"])
async def list_evaluations() -> list[dict[str, Any]]:
    runner = _get_evaluation_runner()
    return [_evaluation_run_dict(r) for r in runner.list_runs()]


@router.get("/evaluations/{evaluation_run_id}", response_model=dict[str, Any], tags=["evaluations"])
async def get_evaluation(evaluation_run_id: str) -> dict[str, Any]:
    from app.evaluation.store import EvaluationNotFoundError

    runner = _get_evaluation_runner()
    try:
        record = runner.get_record(evaluation_run_id)
    except EvaluationNotFoundError as exc:
        _raise_not_found(exc, f"Evaluation run not found: {evaluation_run_id}")
    return _evaluation_run_dict(record)


@router.get(
    "/evaluations/{evaluation_run_id}/results",
    response_model=list[dict[str, Any]],
    tags=["evaluations"],
)
async def get_evaluation_results(evaluation_run_id: str) -> list[dict[str, Any]]:
    from app.evaluation.store import EvaluationNotFoundError

    runner = _get_evaluation_runner()
    try:
        runner.get_record(evaluation_run_id)
    except EvaluationNotFoundError as exc:
        _raise_not_found(exc, f"Evaluation run not found: {evaluation_run_id}")
    return [_case_execution_dict(e) for e in runner.get_results(evaluation_run_id)]


@router.get(
    "/evaluations/{evaluation_run_id}/summary",
    response_model=dict[str, Any],
    tags=["evaluations"],
)
async def get_evaluation_summary(evaluation_run_id: str) -> dict[str, Any]:
    from app.evaluation.store import EvaluationNotFoundError

    runner = _get_evaluation_runner()
    try:
        runner.get_record(evaluation_run_id)
    except EvaluationNotFoundError as exc:
        _raise_not_found(exc, f"Evaluation run not found: {evaluation_run_id}")
    return _evaluation_summary_dict(runner.get_summary(evaluation_run_id))


# ---------------------------------------------------------------------------
# MCP (M7)
# ---------------------------------------------------------------------------


def _mcp_status_dict(s) -> dict[str, Any]:
    return {
        "name": s.name,
        "transport": s.transport.value,
        "enabled": s.enabled,
        "required": s.required,
        "status": s.status,
        "tool_count": s.tool_count,
        "protocol_version": s.protocol_version,
        "server_info": s.server_info,
        "last_discovered_at": (
            s.last_discovered_at.isoformat() if s.last_discovered_at else None
        ),
        "discovery_latency_ms": s.discovery_latency_ms,
        "last_error": s.last_error,
    }


def _mcp_tool_dict(t) -> dict[str, Any]:
    return {
        "server_name": t.server_name,
        "remote_tool_name": t.remote_name,
        "registry_name": t.registry_name,
        "description": t.description,
        "input_schema": t.input_schema,
        "annotations": t.annotations,
    }


@router.get("/mcp/servers", response_model=list[dict[str, Any]], tags=["mcp"])
async def list_mcp_servers() -> list[dict[str, Any]]:
    """Configured MCP servers with live status (no secrets exposed)."""
    manager = getattr(get_app_context(), "mcp_manager", None)
    if manager is None:
        return []
    import asyncio

    statuses = await manager.discover_all()
    return [_mcp_status_dict(s) for s in statuses]


@router.get("/mcp/tools", response_model=list[dict[str, Any]], tags=["mcp"])
async def list_mcp_tools(server: str | None = None) -> list[dict[str, Any]]:
    """Discovered MCP tools (namespaced registry names)."""
    manager = getattr(get_app_context(), "mcp_manager", None)
    if manager is None:
        return []
    import asyncio

    await manager.discover_all()
    tools = manager.all_tools()
    if server:
        tools = [t for t in tools if t.server_name == server]
    return [_mcp_tool_dict(t) for t in tools]


class MCPRefreshRequest(BaseModel):
    server: str | None = Field(default=None, description="Optional server name")


@router.post("/mcp/refresh", response_model=list[dict[str, Any]], tags=["mcp"])
async def refresh_mcp(body: MCPRefreshRequest | None = None) -> list[dict[str, Any]]:
    """Explicit re-discovery of one or all enabled servers."""
    from fastapi import HTTPException as _HTTPException

    manager = getattr(get_app_context(), "mcp_manager", None)
    if manager is None:
        raise _HTTPException(status_code=404, detail="MCP is not configured")
    if body is not None and body.server and body.server not in manager.server_names:
        raise _HTTPException(status_code=404, detail=f"Unknown MCP server: {body.server}")
    import asyncio

    try:
        statuses = await manager.refresh(body.server if body else None)
    except Exception as exc:  # noqa: BLE001 — required-server failure
        raise _HTTPException(status_code=502, detail=str(exc)) from exc
    return [_mcp_status_dict(s) for s in statuses]


# ---------------------------------------------------------------------------
# Models / routing (M8)
# ---------------------------------------------------------------------------


class RoutePreviewRequest(BaseModel):
    """POST /models/route-preview payload."""

    goal: str = Field(default="", description="Task goal (used as routing context)")
    privacy_requirement: str = Field(
        default="any", description="'local_only' or 'any'"
    )
    tags: list[str] = Field(default_factory=list)
    category: str | None = Field(default=None)
    estimated_complexity: str = Field(default="medium")


def _provider_dict(name: str, cfg) -> dict[str, Any]:
    return {
        "name": name,
        "provider": cfg.provider,
        "model": cfg.model,
        "enabled": cfg.enabled,
        "is_default": cfg.is_default,
        "privacy": cfg.privacy.value,
        "tags": list(cfg.tags),
        "base_url": cfg.base_url,
        "api_key_env": cfg.api_key_env,
        "capabilities": {
            "structured_actions": cfg.capabilities.supports_structured_actions,
            "tools": cfg.capabilities.supports_tools,
            "long_context": cfg.capabilities.supports_long_context,
        },
        "input_cost_per_million": cfg.input_cost_per_million,
        "output_cost_per_million": cfg.output_cost_per_million,
        "expected_latency_ms": cfg.expected_latency_ms,
    }


def _decision_dict(decision) -> dict[str, Any]:
    return {
        "selected_provider": decision.provider_name,
        "selected_model": decision.model_name,
        "policy": decision.policy,
        "reason": decision.reason,
        "created_at": decision.created_at.isoformat() if decision.created_at else None,
        "candidate_scores": [
            {
                "provider_name": c.provider_name,
                "model_name": c.model_name,
                "score": c.score,
                "available": c.available,
                "excluded_reason": c.excluded_reason,
            }
            for c in decision.candidate_scores
        ],
        "metadata": decision.metadata,
    }


def _routing_registry():
    """Return the process-wide provider registry (or 404 when routing inactive)."""
    ctx = get_app_context()
    provider = getattr(ctx, "routed_provider", None)
    if provider is None or not hasattr(provider, "_registry"):
        raise HTTPException(
            status_code=404, detail="Model routing is not configured"
        )
    return provider._registry, provider  # type: ignore[attr-defined]


@router.get("/models", response_model=list[dict[str, Any]], tags=["models"])
async def list_models() -> list[dict[str, Any]]:
    """Configured model providers (no secrets exposed)."""
    try:
        registry, _ = _routing_registry()
    except HTTPException:
        return []
    return [_provider_dict(n, registry.get_config(n)) for n in registry.names()]


@router.get("/models/status", response_model=list[dict[str, Any]], tags=["models"])
async def models_status() -> list[dict[str, Any]]:
    """Live availability of every configured provider (best-effort ping)."""
    try:
        registry, _ = _routing_registry()
    except HTTPException:
        return []
    health = registry.refresh_health()
    out = []
    for name in registry.names():
        h = health.get(name, registry.health(name))
        out.append(
            {
                "name": name,
                "model": registry.get_config(name).model,
                "available": h.available,
                "checked_at": h.checked_at.isoformat() if h.checked_at else None,
                "error": h.error,
            }
        )
    return out


@router.post("/models/route-preview", response_model=dict[str, Any], tags=["models"])
async def route_preview(body: RoutePreviewRequest) -> dict[str, Any]:
    """Evaluate routing WITHOUT creating a Task/Run or calling the model.

    The preview only consults the registry + configured router policy; it never
    invokes a provider and never persists anything.
    """
    import asyncio

    try:
        registry, provider = _routing_registry()
    except HTTPException as exc:
        raise HTTPException(
            status_code=404, detail="Model routing is not configured"
        ) from exc

    from app.routing.models import RoutingContext

    context = RoutingContext(
        goal=body.goal,
        task_tags=list(body.tags),
        requires_tools=True,
        requires_mcp=False,
        memory_enabled=False,
        approval_sensitive=False,
        estimated_complexity=body.estimated_complexity,
        privacy_requirement=body.privacy_requirement,
        task_category=body.category,
    )
    try:
        decision = await provider.preview(context)
    except Exception as exc:  # noqa: BLE001 — preview must surface routing errors
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _decision_dict(decision)


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _run_to_dict(run: Run) -> dict[str, Any]:
    return {
        "id": run.id,
        "task_id": run.task_id,
        "status": run.status.value,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "error": run.error,
    }


def _step_to_dict(step: Step) -> dict[str, Any]:
    return {
        "id": step.id,
        "run_id": step.run_id,
        "step_number": step.step_number,
        "created_at": step.created_at.isoformat(),
        "finished_at": step.finished_at.isoformat() if step.finished_at else None,
    }
