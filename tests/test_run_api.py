"""Tests for M0B API endpoints: execution and inspection.

Uses a patched engine so no real model provider is needed.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.runtime.result import RunResult
from app.tasks.models import RunStatus


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


async def _create_task(client: AsyncClient, goal: str = "Find the largest number.") -> str:
    resp = await client.post("/tasks", json={"goal": goal})
    assert resp.status_code == 201
    return resp.json()["id"]


# ---------------------------------------------------------------------------
# POST /tasks/{task_id}/run
# ---------------------------------------------------------------------------


async def test_run_task_returns_completed_result(client: AsyncClient) -> None:
    task_id = await _create_task(client)

    mock_result = RunResult(
        task_id=task_id,
        run_id="run-001",
        status=RunStatus.COMPLETED,
        result="The answer is 42.",
        steps_executed=3,
    )

    with patch("app.api.routes._build_engine") as mock_build:
        engine_mock = AsyncMock()
        engine_mock.run.return_value = mock_result
        mock_build.return_value = engine_mock

        resp = await client.post(f"/tasks/{task_id}/run")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["result"] == "The answer is 42."
    assert body["steps_executed"] == 3


async def test_run_task_returns_failed_result(client: AsyncClient) -> None:
    task_id = await _create_task(client)

    mock_result = RunResult(
        task_id=task_id,
        run_id="run-002",
        status=RunStatus.FAILED,
        error="Model provider error: connection refused",
        steps_executed=1,
    )

    with patch("app.api.routes._build_engine") as mock_build:
        engine_mock = AsyncMock()
        engine_mock.run.return_value = mock_result
        mock_build.return_value = engine_mock

        resp = await client.post(f"/tasks/{task_id}/run")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "failed"
    assert body["error"] is not None


async def test_run_task_404_for_unknown_task(client: AsyncClient) -> None:
    resp = await client.post("/tasks/nonexistent-task-id/run")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /tasks/{task_id}/runs
# ---------------------------------------------------------------------------


async def test_list_runs_empty_before_any_execution(client: AsyncClient) -> None:
    task_id = await _create_task(client)
    resp = await client.get(f"/tasks/{task_id}/runs")
    assert resp.status_code == 200
    assert resp.json() == []


async def test_list_runs_404_for_unknown_task(client: AsyncClient) -> None:
    resp = await client.get("/tasks/no-such-task/runs")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /runs/{run_id}
# ---------------------------------------------------------------------------


async def test_get_run_404_for_unknown_run(client: AsyncClient) -> None:
    resp = await client.get("/runs/no-such-run")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /runs/{run_id}/steps
# ---------------------------------------------------------------------------


async def test_get_steps_404_for_unknown_run(client: AsyncClient) -> None:
    resp = await client.get("/runs/unknown-run/steps")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /runs/{run_id}/traces
# ---------------------------------------------------------------------------


async def test_get_traces_404_for_unknown_run(client: AsyncClient) -> None:
    resp = await client.get("/runs/unknown-run/traces")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Full round-trip: create → run → inspect (with real engine + mock provider)
# ---------------------------------------------------------------------------


async def test_full_round_trip_create_run_inspect(tmp_path: Path) -> None:
    """End-to-end: POST /tasks → POST /tasks/{id}/run → GET /runs/{id}/traces."""
    from app.runtime.engine import AgentEngine
    from app.runtime.limits import RuntimeLimits
    from app.runs.service import RunService
    from app.tasks.service import TaskService
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.registry import ToolRegistry
    from app.tracing.tracer import InMemoryTracer
    from app.tools.executor import ToolExecutor
    from tests.fakes import MockModelProvider, make_finish_response

    # Write a workspace file
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")

    registry = ToolRegistry()
    registry.register(ListFilesTool(workspace_path=tmp_path))

    ts = TaskService()
    rs = RunService()
    tracer = InMemoryTracer()
    provider = MockModelProvider([make_finish_response("all done")])
    limits = RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5)

    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=limits.tool_timeout_seconds,
    )

    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ts,
        run_service=rs,
        tracer=tracer,
        limits=limits,
    )

    task = ts.create(goal="Just finish quickly.")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status == RunStatus.COMPLETED
    assert result.result == "all done"
    assert result.steps_executed == 1

    # Verify run is stored
    runs = rs.list_runs_for_task(task.id)
    assert len(runs) == 1
    assert runs[0].status == RunStatus.COMPLETED

    # Verify trace stored
    traces = tracer.get_by_run(result.run_id)
    assert len(traces) == 1
    assert traces[0].parsed_action["type"] == "finish"


# ---------------------------------------------------------------------------
# Resume endpoint (M2)
# ---------------------------------------------------------------------------


async def test_resume_unknown_run_returns_404(client: AsyncClient) -> None:
    resp = await client.post("/runs/does-not-exist/resume")
    assert resp.status_code == 404


async def test_resume_completed_run_returns_409(client: AsyncClient) -> None:
    from app.api.routes import get_app_context
    from app.tasks.models import Run, RunStatus

    ctx = get_app_context()
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    run.complete()
    ctx.run_service.save(run)

    resp = await client.post(f"/runs/{run.id}/resume")
    assert resp.status_code == 409


async def test_resume_failed_run_returns_409(client: AsyncClient) -> None:
    from app.api.routes import get_app_context

    ctx = get_app_context()
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    run.fail(error="boom")
    ctx.run_service.save(run)

    resp = await client.post(f"/runs/{run.id}/resume")
    assert resp.status_code == 409


async def test_resume_endpoint_returns_engine_result(client: AsyncClient) -> None:
    from unittest.mock import AsyncMock, patch

    from app.runtime.result import RunResult
    from app.tasks.models import RunStatus

    mock_result = RunResult(
        task_id="t-1", run_id="r-1",
        status=RunStatus.COMPLETED, result="resumed", steps_executed=7,
    )
    with patch("app.api.routes._build_engine") as mock_build:
        engine_mock = AsyncMock()
        engine_mock.resume.return_value = mock_result
        mock_build.return_value = engine_mock

        resp = await client.post("/runs/r-1/resume")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["result"] == "resumed"
    assert body["steps_executed"] == 7


# ---------------------------------------------------------------------------
# GET /runs/{run_id}/memory  (M3)
# ---------------------------------------------------------------------------


async def test_memory_endpoint_404_for_unknown_run(client: AsyncClient) -> None:
    resp = await client.get("/runs/does-not-exist/memory")
    assert resp.status_code == 404


async def test_memory_endpoint_returns_empty_for_run_with_no_writes(client: AsyncClient) -> None:
    from app.api.routes import get_app_context

    ctx = get_app_context()
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    ctx.run_service.save(run)

    resp = await client.get(f"/runs/{run.id}/memory")
    assert resp.status_code == 200
    assert resp.json() == []

