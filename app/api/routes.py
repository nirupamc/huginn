"""FastAPI route definitions for Huginn.

M0A endpoints:
    GET  /health                       — liveness probe
    POST /tasks                        — create a new in-memory Task
    GET  /tasks/{task_id}              — retrieve a Task by ID

M0B endpoints:
    POST /tasks/{task_id}/run          — execute the agent loop for a Task
    GET  /tasks/{task_id}/runs         — list all Runs for a Task
    GET  /runs/{run_id}                — retrieve a Run by ID
    GET  /runs/{run_id}/steps          — list all Steps for a Run
    GET  /runs/{run_id}/traces         — list all TraceRecords for a Run
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.config import settings
from app.runtime.errors import AgentRuntimeError
from app.runtime.result import RunResult
from app.runs.service import RunNotFoundError, run_service
from app.tasks.models import CreateTaskRequest, Run, Step, TaskResponse
from app.tasks.service import TaskNotFoundError, task_service
from app.tracing.models import TraceRecord

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Dependency: build a fresh engine for each execution request
# ---------------------------------------------------------------------------


def _build_engine():  # type: ignore[return]
    """Construct an AgentEngine wired to the application-level singletons."""
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.runtime.engine import AgentEngine
    from app.runtime.limits import DEFAULT_LIMITS
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool
    from app.tools.registry import ToolRegistry
    from app.tracing.tracer import InMemoryTracer

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(ReadFileTool())
    registry.register(ListFilesTool())

    return AgentEngine(
        provider=OpenAICompatibleProvider(),
        registry=registry,
        task_service=task_service,
        run_service=run_service,
        tracer=_app_tracer(),
        limits=DEFAULT_LIMITS,
    )


# Module-level tracer singleton so traces survive across requests.
_tracer_instance = None


def _app_tracer():
    global _tracer_instance
    if _tracer_instance is None:
        from app.tracing.tracer import InMemoryTracer
        _tracer_instance = InMemoryTracer()
    return _tracer_instance


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@router.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok", "service": settings.app_name}


# ---------------------------------------------------------------------------
# Tasks (M0A)
# ---------------------------------------------------------------------------


@router.post(
    "/tasks",
    status_code=status.HTTP_201_CREATED,
    response_model=TaskResponse,
    tags=["tasks"],
)
async def create_task(request: CreateTaskRequest) -> TaskResponse:
    """Create a new Task from a goal string."""
    task = task_service.create(goal=request.goal)
    logger.info("Task created: id=%s goal=%r", task.id, task.goal)
    return TaskResponse.from_task(task)


@router.get(
    "/tasks/{task_id}",
    response_model=TaskResponse,
    tags=["tasks"],
)
async def get_task(task_id: str) -> TaskResponse:
    """Retrieve a Task by its ID."""
    try:
        task = task_service.get(task_id)
    except TaskNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task not found: {task_id}",
        )
    return TaskResponse.from_task(task)


# ---------------------------------------------------------------------------
# Execution (M0B)
# ---------------------------------------------------------------------------


@router.post(
    "/tasks/{task_id}/run",
    response_model=RunResult,
    tags=["execution"],
    status_code=status.HTTP_200_OK,
)
async def run_task(task_id: str) -> RunResult:
    """Execute the agent loop for a Task.

    The call is synchronous — it returns once the run completes or fails.
    The Task must already exist (create it first with POST /tasks).
    """
    try:
        task = task_service.get(task_id)
    except TaskNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task not found: {task_id}",
        )

    engine = _build_engine()
    result = await engine.run(task_id=task_id, goal=task.goal)
    return result


# ---------------------------------------------------------------------------
# Run inspection (M0B)
# ---------------------------------------------------------------------------


@router.get(
    "/tasks/{task_id}/runs",
    response_model=list[dict[str, Any]],
    tags=["execution"],
)
async def list_runs(task_id: str) -> list[dict[str, Any]]:
    """List all Runs for a Task."""
    try:
        task_service.get(task_id)
    except TaskNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task not found: {task_id}",
        )
    runs = run_service.list_runs_for_task(task_id)
    return [_run_to_dict(r) for r in runs]


@router.get(
    "/runs/{run_id}",
    response_model=dict[str, Any],
    tags=["execution"],
)
async def get_run(run_id: str) -> dict[str, Any]:
    """Retrieve a Run by its ID."""
    try:
        run = run_service.get_run(run_id)
    except RunNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run not found: {run_id}",
        )
    return _run_to_dict(run)


@router.get(
    "/runs/{run_id}/steps",
    response_model=list[dict[str, Any]],
    tags=["execution"],
)
async def list_steps(run_id: str) -> list[dict[str, Any]]:
    """List all Steps for a Run in step-number order."""
    try:
        steps = run_service.get_steps(run_id)
    except RunNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run not found: {run_id}",
        )
    return [_step_to_dict(s) for s in steps]


@router.get(
    "/runs/{run_id}/traces",
    response_model=list[dict[str, Any]],
    tags=["execution"],
)
async def list_traces(run_id: str) -> list[dict[str, Any]]:
    """List all TraceRecords for a Run in append order."""
    try:
        run_service.get_run(run_id)
    except RunNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run not found: {run_id}",
        )
    tracer = _app_tracer()
    records = tracer.get_by_run(run_id)
    return [r.model_dump() for r in records]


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
