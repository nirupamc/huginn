"""M5 API tests — timeline and metrics endpoints.

Uses the shared in-memory AppContext (same strategy as test_run_api) with a
real AgentEngine driven by MockModelProvider so the endpoints serve genuine
telemetry.
"""

from __future__ import annotations

from httpx import ASGITransport, AsyncClient

from app.main import app
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.tools.builtin.calculator import CalculatorTool
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from tests.fakes import MockModelProvider, make_finish_response, make_tool_response


async def _client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def _completed_run() -> tuple[str, str]:
    from app.api import routes

    ctx = routes.get_app_context()
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    executor = ToolExecutor(registry=registry, default_timeout_seconds=5)
    provider = MockModelProvider([
        make_tool_response("calculator", {"expression": "2+2"}),
        make_finish_response("4"),
    ])
    engine = AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        telemetry_service=ctx.telemetry_service,
        limits=RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal="api metrics demo")
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status.value == "completed"
    return task.id, result.run_id


async def test_timeline_endpoint_returns_ordered_events() -> None:
    _, run_id = await _completed_run()

    async with await _client() as ac:
        resp = await ac.get(f"/runs/{run_id}/timeline")
        assert resp.status_code == 200
        events = resp.json()
        assert len(events) > 0
        seqs = [e["sequence"] for e in events]
        assert seqs == sorted(seqs)
        types = [e["event_type"] for e in events]
        assert types[0] == "RUN_STARTED"
        assert "MODEL_CALL_COMPLETED" in types
        assert "TOOL_CALL_COMPLETED" in types


async def test_timeline_endpoint_filters_by_event_type() -> None:
    _, run_id = await _completed_run()

    async with await _client() as ac:
        resp = await ac.get(f"/runs/{run_id}/timeline?event_type=TOOL_CALL_COMPLETED")
        assert resp.status_code == 200
        events = resp.json()
        assert len(events) == 1
        assert events[0]["event_type"] == "TOOL_CALL_COMPLETED"
        assert events[0]["payload"]["tool_name"] == "calculator"


async def test_metrics_endpoint_returns_aggregates() -> None:
    _, run_id = await _completed_run()

    async with await _client() as ac:
        resp = await ac.get(f"/runs/{run_id}/metrics")
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_call_count"] == 2
        assert body["tool_call_count"] == 1
        assert body["memory_retrieval_count"] >= 1
        assert body["token_usage_complete"] is False  # mock provider reports no usage
        assert body["cost"] is None
        assert body["step_count"] == 2


async def test_timeline_and_metrics_404_for_unknown_run() -> None:
    async with await _client() as ac:
        resp = await ac.get("/runs/no-such-run/timeline")
        assert resp.status_code == 404

        resp = await ac.get("/runs/no-such-run/metrics")
        assert resp.status_code == 404


async def test_traces_endpoint_contract_unchanged() -> None:
    """§25/§43 — the pre-existing /traces endpoint still serves TraceRecords."""
    task_id, run_id = await _completed_run()

    async with await _client() as ac:
        resp = await ac.get(f"/runs/{run_id}/traces")
        assert resp.status_code == 200
        traces = resp.json()
        assert len(traces) == 2
        # TraceRecord shape (not telemetry shape).
        assert {"step_number", "model_output", "parsed_action"} <= set(traces[0].keys())
        assert traces[0]["parsed_action"]["type"] == "tool"
