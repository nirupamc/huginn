"""FastAPI route definitions for Huginn — M1 update.

M1 change: ``_build_engine()`` now creates a ``ToolExecutor`` and passes it
to ``AgentEngine``.  All existing endpoints are preserved unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.config import settings
from app.runtime.result import RunResult
from app.runs.service import RunNotFoundError, run_service
from app.tasks.models import CreateTaskRequest, Run, Step, TaskResponse
from app.tasks.service import TaskNotFoundError, task_service
from app.tracing.models import TraceRecord

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Application-level singletons
# ---------------------------------------------------------------------------

_tracer_instance = None


def _app_tracer():
    global _tracer_instance
    if _tracer_instance is None:
        from app.tracing.tracer import InMemoryTracer
        _tracer_instance = InMemoryTracer()
    return _tracer_instance


def _build_engine():
    """Construct an AgentEngine wired to the application-level singletons."""
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.runtime.engine import AgentEngine
    from app.runtime.limits import DEFAULT_LIMITS
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool
    from app.tools.executor import ToolExecutor
    from app.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(ReadFileTool())
    registry.register(ListFilesTool())

    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=DEFAULT_LIMITS.tool_timeout_seconds,
    )

    return AgentEngine(
        provider=OpenAICompatibleProvider(),
        registry=registry,
        executor=executor,
        task_service=task_service,
        run_service=run_service,
        tracer=_app_tracer(),
        limits=DEFAULT_LIMITS,
    )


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
    task = task_service.create(goal=request.goal)
    logger.info("Task created: id=%s goal=%r", task.id, task.goal)
    return TaskResponse.from_task(task)


@router.get("/tasks/{task_id}", response_model=TaskResponse, tags=["tasks"])
async def get_task(task_id: str) -> TaskResponse:
    try:
        task = task_service.get(task_id)
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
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
        task = task_service.get(task_id)
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")

    engine = _build_engine()
    return await engine.run(task_id=task_id, goal=task.goal)


@router.get("/tasks/{task_id}/runs", response_model=list[dict[str, Any]], tags=["execution"])
async def list_runs(task_id: str) -> list[dict[str, Any]]:
    try:
        task_service.get(task_id)
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
    return [_run_to_dict(r) for r in run_service.list_runs_for_task(task_id)]


@router.get("/runs/{run_id}", response_model=dict[str, Any], tags=["execution"])
async def get_run(run_id: str) -> dict[str, Any]:
    try:
        run = run_service.get_run(run_id)
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return _run_to_dict(run)


@router.get("/runs/{run_id}/steps", response_model=list[dict[str, Any]], tags=["execution"])
async def list_steps(run_id: str) -> list[dict[str, Any]]:
    try:
        steps = run_service.get_steps(run_id)
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return [_step_to_dict(s) for s in steps]


@router.get("/runs/{run_id}/traces", response_model=list[dict[str, Any]], tags=["execution"])
async def list_traces(run_id: str) -> list[dict[str, Any]]:
    try:
        run_service.get_run(run_id)
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return [r.model_dump() for r in _app_tracer().get_by_run(run_id)]


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _run_to_dict(run: Run) -> dict[str, Any]:
    return {
        "id": run.id,
        "task_id": run.task_id,
        "status": run.status,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
    }


def _step_to_dict(step: Step) -> dict[str, Any]:
    return {
        "id": step.id,
        "run_id": step.run_id,
        "step_number": step.step_number,
        "created_at": step.created_at.isoformat(),
        "finished_at": step.finished_at.isoformat() if step.finished_at else None,
    }
