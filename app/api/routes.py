"""FastAPI route definitions for Huginn — M2 update.

M2 change: all execution/inspection endpoints are backed by a durable
``AppContext`` (SQLite by default) so state survives process restarts.  A new
``POST /runs/{run_id}/resume`` endpoint continues an interrupted Run on the
same Task/Run.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, status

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
