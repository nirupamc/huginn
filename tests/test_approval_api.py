"""M4 API tests — approval endpoints.

Uses the shared in-memory AppContext (same strategy as test_run_api) and
drives a real AgentEngine with a MockModelProvider to produce a genuinely
paused WAITING_FOR_APPROVAL run before exercising the endpoints.

``routes._build_engine`` is patched to return engines wired to the SAME
services but with deterministic mock providers and a counting tool, so the
approve/deny endpoints exercise their real continuation logic.
"""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from tests.fakes import MockModelProvider, make_finish_response, make_tool_response
from tests.test_approvals import CountingWriteTool


async def _client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def _make_engine_for(ctx, provider, tool):
    limits = RuntimeLimits(max_steps=10, model_timeout_seconds=5, tool_timeout_seconds=5)
    registry = ToolRegistry()
    registry.register(tool)
    executor = ToolExecutor(registry=registry, default_timeout_seconds=5)
    return AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        approval_service=ctx.approval_service,
        limits=limits,
    )


async def _paused_run(continuation_engines: list[AgentEngine]):
    """Create a run paused at WAITING_FOR_APPROVAL inside the shared context."""
    from unittest.mock import patch

    from app.api import routes

    ctx = routes.get_app_context()
    tool = CountingWriteTool()
    provider = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "api_demo.txt", "content": "hi"}),
    ])
    engine = _make_engine_for(ctx, provider, tool)
    task = ctx.task_service.create(goal="api approval demo")
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status.value == "waiting_for_approval"

    # The API layer builds fresh engines per request — hand it ours (reusing
    # the last one if further decisions arrive, e.g. duplicate approve calls).
    queue = list(continuation_engines)

    def _next_engine():
        nonlocal queue
        if len(queue) > 1:
            return queue.pop(0)
        return queue[0]

    patcher = patch(
        "app.api.routes._build_engine",
        side_effect=_next_engine,
    )
    patcher.start()
    return task.id, result.run_id, result.approval_request_id, tool, patcher


def _continuation(ctx, responses, tool) -> AgentEngine:
    return _make_engine_for(ctx, MockModelProvider(responses), tool)


async def test_list_run_approvals_and_get_by_id() -> None:
    task_id, run_id, approval_id, _, patcher = await _paused_run([])
    patcher.stop()

    async with await _client() as ac:
        resp = await ac.get(f"/runs/{run_id}/approvals")
        assert resp.status_code == 200
        items = resp.json()
        assert len(items) == 1
        body = items[0]
        assert body["id"] == approval_id
        assert body["status"] == "pending"
        assert body["tool_name"] == "write_workspace_note"
        assert body["tool_arguments"] == {"path": "api_demo.txt", "content": "hi"}
        assert body["run_id"] == run_id
        assert body["task_id"] == task_id

        resp = await ac.get(f"/approvals/{approval_id}")
        assert resp.status_code == 200
        assert resp.json()["id"] == approval_id


async def test_get_unknown_approval_returns_404() -> None:
    async with await _client() as ac:
        resp = await ac.get("/approvals/no-such-id")
        assert resp.status_code == 404


async def test_list_approvals_unknown_run_returns_404() -> None:
    async with await _client() as ac:
        resp = await ac.get("/runs/no-such-run/approvals")
        assert resp.status_code == 404


async def test_approve_endpoint_executes_and_returns_run_result() -> None:
    from app.api import routes

    ctx = routes.get_app_context()
    cont = _continuation(ctx, [make_finish_response("api approve done")], CountingWriteTool())
    _, run_id, approval_id, tool, patcher = await _paused_run([cont])

    try:
        async with await _client() as ac:
            resp = await ac.post(f"/approvals/{approval_id}/approve", json={"reason": "ok"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "completed"
            assert body["run_id"] == run_id
    finally:
        patcher.stop()

    # The counting tool belongs to the CONTINUATION engine the API built.
    cont_tool = cont._registry.get("write_workspace_note")
    assert cont_tool.call_count == 1

    approval = ctx.approval_service.get(approval_id)
    assert approval.status.value == "approved"


async def test_deny_endpoint_continues_with_denial() -> None:
    from app.api import routes

    ctx = routes.get_app_context()
    cont = _continuation(ctx, [make_finish_response("refused")], CountingWriteTool())
    _, _, approval_id, _, patcher = await _paused_run([cont])

    try:
        async with await _client() as ac:
            resp = await ac.post(f"/approvals/{approval_id}/deny")
            assert resp.status_code == 200
            assert resp.json()["status"] == "completed"
    finally:
        patcher.stop()

    cont_tool = cont._registry.get("write_workspace_note")
    assert cont_tool.call_count == 0


async def test_duplicate_approve_returns_409_and_does_not_reexecute() -> None:
    from app.api import routes

    ctx = routes.get_app_context()
    cont = _continuation(ctx, [make_finish_response("only once")], CountingWriteTool())
    _, _, approval_id, _, patcher = await _paused_run([cont])

    try:
        async with await _client() as ac:
            first = await ac.post(f"/approvals/{approval_id}/approve")
            assert first.status_code == 200

            second = await ac.post(f"/approvals/{approval_id}/approve")
            assert second.status_code == 409
    finally:
        patcher.stop()

    cont_tool = cont._registry.get("write_workspace_note")
    assert cont_tool.call_count == 1


async def test_resume_paused_run_returns_409_with_approval_hint() -> None:
    _, run_id, approval_id, tool, patcher = await _paused_run([])
    patcher.stop()

    async with await _client() as ac:
        resp = await ac.post(f"/runs/{run_id}/resume")
        assert resp.status_code == 409
        detail = resp.json()["detail"]
        assert approval_id in str(detail)

    assert tool.call_count == 0
