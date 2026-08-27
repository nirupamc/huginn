"""M7 integration tests — real stdio MCP server through the normal runtime.

Every test drives actual ``AgentEngine`` / ``ToolExecutor`` /
``ApprovalPolicy`` paths against the deterministic local MCP server
(``mcp_servers/test_server.py``) started as a child process.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.evaluation.runner import EvaluationRunner
from app.mcp.models import MCPToolDefinition
from app.models.base import Usage
from app.persistence.context import build_app_context
from app.persistence.repositories.sqlite_evaluation import SqliteEvaluationRepository
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.telemetry.metrics import compute_run_metrics
from tests.fakes import MockModelProvider, make_finish_response, make_tool_response

SERVER_SCRIPT = Path(__file__).resolve().parent.parent / "mcp_servers" / "test_server.py"


# ---------------------------------------------------------------------------
# Fixtures/helpers
# ---------------------------------------------------------------------------


def _server_config(name: str, workspace: Path, *, required: bool = False,
                   timeout_seconds: float = 30.0):
    from app.mcp.models import MCPServerConfig

    policies = [
        {"tool": t, "risk_level": "low", "requires_approval": False}
        for t in (
            "echo", "add", "get_project_info", "slow_tool", "fail_once",
            "invocation_counter", "reset_invocations", "configure_tools",
            "tool_a", "tool_b", "search", "read_file",
        )
    ]
    policies.append(
        {"tool": "write_demo_note", "risk_level": "medium", "requires_approval": True}
    )
    return MCPServerConfig(
        name=name,
        transport="stdio",
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env={"MCP_DEMO_WORKSPACE": str(workspace)},
        timeout_seconds=timeout_seconds,
        required=required,
        tool_policies=policies,
    )


async def _make_context(tmp_path: Path, servers=None):
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    if servers is None:
        servers = [_server_config("test", tmp_path / "mcpws")]
    from app.mcp.manager import MCPManager

    manager = MCPManager(servers, telemetry_service=ctx.telemetry_service)
    ctx.mcp_manager = manager
    return ctx, manager


async def _shutdown(manager) -> None:
    if manager is not None:
        await manager.shutdown()


def _limits(**kw):
    base = dict(max_steps=8, model_timeout_seconds=10, tool_timeout_seconds=10)
    base.update(kw)
    return RuntimeLimits(**base)


async def _types(ctx, run_id: str) -> list[str]:
    events = ctx.telemetry_service.list_by_run(run_id)
    return [e.event_type.value for e in events]


# ---------------------------------------------------------------------------
# §40 — stdio discovery + normal execution path
# ---------------------------------------------------------------------------


async def test_stdio_discovery_registers_namespaced_tools(tmp_path: Path) -> None:
    ctx, manager = await _make_context(tmp_path)
    try:
        statuses = await manager.discover_all()
        assert statuses[0].status == "connected"
        assert statuses[0].protocol_version           # negotiated modern version
        assert statuses[0].tool_count >= 9

        registry = await ctx.abuild_engine.__wrapped__ if False else None
        # Build an engine to force attachment, then inspect its registry.
        engine = await ctx.abuild_engine(
            MockModelProvider([make_finish_response("ok")]), limits=_limits(),
        )
        names = {t.name for t in engine._registry.list()}
        for expected in (
            "mcp.test.echo", "mcp.test.add", "mcp.test.write_demo_note",
            "mcp.test.get_project_info",
        ):
            assert expected in names
        # Source tracking (§34).
        adapter = engine._registry.get("mcp.test.echo")
        meta = adapter.source_metadata
        assert meta["source"] == "mcp"
        assert meta["remote_tool"] == "echo"
        # Built-ins still present alongside MCP tools.
        assert "calculator" in names
    finally:
        await _shutdown(manager)


async def test_stdio_execution_through_normal_executor(tmp_path: Path) -> None:
    ctx, manager = await _make_context(tmp_path)
    try:
        provider = MockModelProvider([
            make_tool_response("mcp.test.echo", {"message": "huginn-m7"}),
            make_finish_response("done"),
        ])
        engine = await ctx.abuild_engine(provider, limits=_limits())
        task = ctx.task_service.create(goal="use echo")
        result = await engine.run(task_id=task.id, goal=task.goal)

        assert result.status.value == "completed"
        types = await _types(ctx, result.run_id)
        # Standard tool telemetry present because MCP tools ARE tools (§35).
        assert types.count("TOOL_CALL_COMPLETED") == 1
        # Supplemental MCP events present too.
        assert "MCP_TOOL_CALL_STARTED" in types
        assert "MCP_TOOL_CALL_COMPLETED" in types
        # Observation fed back to the model contained the echoed text.
        second_call_messages = provider.calls[1]["messages"]
        assert any("huginn-m7" in m["content"] for m in second_call_messages)
    finally:
        await _shutdown(manager)


async def test_structured_result_normalised_into_output(tmp_path: Path) -> None:
    ctx, manager = await _make_context(tmp_path)
    try:
        provider = MockModelProvider([
            make_tool_response("mcp.test.get_project_info"),
            make_finish_response("done"),
        ])
        engine = await ctx.abuild_engine(provider, limits=_limits())
        task = ctx.task_service.create(goal="info")
        result = await engine.run(task_id=task.id, goal=task.goal)
        assert result.status.value == "completed"

        # The model received the tool's JSON content as the observation.
        res, _defn = await manager.call_by_registry_name(
            "mcp.test.get_project_info", {},
        )
        assert res.success is True
        assert any("huginn" in part for part in res.text_parts)   # text preserved
        # Deterministic normalisation: adapter output joins parts with \n and
        # appends structured JSON when the server provides it (unit-tested).
        steps = ctx.run_service.get_steps(result.run_id)
        assert any("get_project_info" in (s.observation or "") for s in steps)
    finally:
        await _shutdown(manager)


# ---------------------------------------------------------------------------
# Collisions (§43/§44)
# ---------------------------------------------------------------------------


async def test_builtin_collision_is_namespaced_builtin_untouched(tmp_path: Path) -> None:
    """Remote 'read_file' must not displace Huginn's built-in read_file."""
    ctx, manager = await _make_context(tmp_path)
    try:
        engine = await ctx.abuild_engine(
            MockModelProvider([make_finish_response("ok")]), limits=_limits(),
        )
        names = {t.name for t in engine._registry.list()}
        assert "read_file" in names                       # built-in intact
        assert "mcp.test.read_file" in names              # MCP version namespaced
        builtin = engine._registry.get("read_file")
        assert getattr(builtin, "source_metadata", None) is None
    finally:
        await _shutdown(manager)


async def test_cross_server_collision_both_namespaced(tmp_path: Path) -> None:
    ws = tmp_path / "mcpws"
    ctx, manager = await _make_context(
        tmp_path,
        servers=[
            _server_config("alpha", ws),
            _server_config("beta", ws),
        ],
    )
    try:
        engine = await ctx.abuild_engine(
            MockModelProvider([make_finish_response("ok")]), limits=_limits(),
        )
        names = {t.name for t in engine._registry.list()}
        assert "mcp.alpha.search" in names
        assert "mcp.beta.search" in names
        # Distinct adapters.
        assert engine._registry.get("mcp.alpha.search") is not \
            engine._registry.get("mcp.beta.search")
    finally:
        await _shutdown(manager)


# ---------------------------------------------------------------------------
# Degraded startup (§29/§30)
# ---------------------------------------------------------------------------


async def test_optional_server_failure_does_not_kill_startup(tmp_path: Path) -> None:
    from app.mcp.models import MCPServerConfig

    broken = MCPServerConfig(
        name="broken", transport="stdio",
        command=sys.executable,
        args=["-c", "import sys; sys.exit(3)"],
        required=False,
    )
    ctx, manager = await _make_context(
        tmp_path, servers=[_server_config("good", tmp_path / "w1"), broken],
    )
    try:
        statuses = await manager.discover_all()
        by_name = {s.name: s for s in statuses}
        assert by_name["good"].status == "connected"
        assert by_name["broken"].status == "failed"
        assert by_name["broken"].last_error

        # Runtime still usable with only the healthy server attached.
        engine = await ctx.abuild_engine(
            MockModelProvider([make_finish_response("ok")]), limits=_limits(),
        )
        assert "mcp.good.echo" in {t.name for t in engine._registry.list()}
    finally:
        await _shutdown(manager)


async def test_required_server_failure_raises(tmp_path: Path) -> None:
    from app.mcp.models import MCPServerConfig

    broken = MCPServerConfig(
        name="critical", transport="stdio",
        command=sys.executable,
        args=["-c", "import sys; sys.exit(3)"],
        required=True,
    )
    ctx, manager = await _make_context(tmp_path, servers=[broken])
    try:
        from app.mcp.errors import MCPConnectionError

        with pytest.raises(MCPConnectionError):
            await manager.discover_all()
    finally:
        await _shutdown(manager)


# ---------------------------------------------------------------------------
# Timeout (§22), disconnect (§47), retry (§48)
# ---------------------------------------------------------------------------


async def test_executor_timeout_remains_authoritative(tmp_path: Path) -> None:
    ctx, manager = await _make_context(tmp_path)
    try:
        provider = MockModelProvider([
            make_tool_response("mcp.test.slow_tool", {"seconds": 30}),
            make_finish_response("moved on"),
        ])
        engine = await ctx.abuild_engine(
            provider, limits=_limits(tool_timeout_seconds=1),
        )
        task = ctx.task_service.create(goal="slow")
        result = await engine.run(task_id=task.id, goal=task.goal)
        assert result.status.value == "completed"      # agent reasoned over failure
        types = await _types(ctx, result.run_id)
        assert "TOOL_CALL_FAILED" in types
        failed = next(e for e in ctx.telemetry_service.list_by_run(result.run_id)
                      if e.event_type.value == "TOOL_CALL_FAILED")
        assert failed.error_code == "TIMEOUT"
    finally:
        await _shutdown(manager)


async def test_disconnected_server_maps_to_temporary_failure(tmp_path: Path) -> None:
    ctx, manager = await _make_context(tmp_path)
    try:
        provider = MockModelProvider([
            make_tool_response("mcp.test.echo", {"message": "x"}),
            make_finish_response("handled outage"),
        ])
        engine = await ctx.abuild_engine(provider, limits=_limits())

        # Simulate the server/connection dying mid-session.
        await manager.shutdown()

        task = ctx.task_service.create(goal="echo")
        result = await engine.run(task_id=task.id, goal=task.goal)
        assert result.status.value == "completed"      # no runtime crash
        failed = next(e for e in ctx.telemetry_service.list_by_run(result.run_id)
                      if e.event_type.value == "TOOL_CALL_FAILED")
        assert failed.error_code == "TEMPORARY_FAILURE"
    finally:
        await _shutdown(manager)


async def test_transient_failure_retries_through_existing_policy(tmp_path: Path) -> None:
    """§48 — a connection-class blip retries via the EXISTING ToolExecutor policy."""
    from app.mcp.adapter import MCPToolAdapter
    from app.mcp.errors import MCPConnectionError
    from app.mcp.models import MCPToolCallResult, MCPServerConfig
    from app.tools.executor import ToolExecutor
    from app.tools.registry import ToolRegistry

    state = {"calls": 0}

    class FlakyOnceManager:
        """First call raises a connection error, second succeeds."""

        async def call_by_registry_name(self, name, arguments):
            state["calls"] += 1
            if state["calls"] == 1:
                raise MCPConnectionError("simulated transport blip")
            return MCPToolCallResult(
                success=True, text_parts=["recovered"], result_kind="complete",
            ), None

    definition = MCPToolDefinition(
        server_name="test",
        remote_name="echo",
        registry_name="mcp.test.echo",
        description="d",
        input_schema={"type": "object"},
    )
    config = MCPServerConfig(name="test", transport="stdio", command="python")
    registry = ToolRegistry()
    registry.register(MCPToolAdapter(FlakyOnceManager(), definition, config))
    executor = ToolExecutor(registry=registry, default_timeout_seconds=10)

    result = await executor.execute("mcp.test.echo", {"message": "x"})
    assert result.success is True
    assert result.attempt_count == 2                 # two attempts…
    assert state["calls"] == 2                       # …second reached the server

    # A second logical invocation starts fresh (retry bookkeeping per-call).
    ok = await executor.execute("mcp.test.echo", {"message": "y"})
    assert ok.success is True and ok.attempt_count == 1


async def test_engine_survives_remote_execution_errors_without_retry(
    tmp_path: Path,
) -> None:
    """§20 — remote is_error results are EXECUTION_ERROR (not retried)."""
    ctx, manager = await _make_context(tmp_path)
    try:
        provider = MockModelProvider([
            make_tool_response("mcp.test.fail_once", {"message": "flaky"}),
            make_finish_response("observed and moved on"),
        ])
        engine = await ctx.abuild_engine(provider, limits=_limits())
        task = ctx.task_service.create(goal="remote error")
        result = await engine.run(task_id=task.id, goal=task.goal)
        assert result.status.value == "completed"

        metrics = compute_run_metrics(ctx.telemetry_service.list_by_run(result.run_id))
        # Remote execution errors are deterministic → exactly ONE attempt.
        assert metrics.tool_call_count == 1
        assert metrics.tool_retry_count == 0
        failed = next(e for e in ctx.telemetry_service.list_by_run(result.run_id)
                      if e.event_type.value == "TOOL_CALL_FAILED")
        assert failed.error_code == "EXECUTION_ERROR"
    finally:
        await _shutdown(manager)


# ---------------------------------------------------------------------------
# Invalid arguments never reach the server (§49)
# ---------------------------------------------------------------------------


async def test_invalid_arguments_blocked_before_remote_call(tmp_path: Path) -> None:
    ctx, manager = await _make_context(tmp_path)
    try:
        provider = MockModelProvider([
            make_tool_response("mcp.test.reset_invocations"),
            make_tool_response("mcp.test.add", {"a": "not-a-number"}),
            make_finish_response("observed errors"),
        ])
        engine = await ctx.abuild_engine(provider, limits=_limits())
        task = ctx.task_service.create(goal="invalid")
        result = await engine.run(task_id=task.id, goal=task.goal)
        assert result.status.value == "completed"

        steps = ctx.run_service.get_steps(result.run_id)
        assert any(
            "INVALID_ARGUMENTS" in (s.observation or "") for s in steps
        )

        # The remote invocation counter proves the bad arguments never
        # reached the server (add is a tracked tool).
        counter, _defn = await manager.call_by_registry_name(
            "mcp.test.invocation_counter", {},
        )
        remote_invocations = counter.structured_content["result"]
        assert remote_invocations == 0

        # Sanity: valid arguments DO reach the server.
        ok, _d = await manager.call_by_registry_name("mcp.test.add", {"a": 1, "b": 2})
        assert ok.success is True
        counter, _ = await manager.call_by_registry_name(
            "mcp.test.invocation_counter", {},
        )
        assert counter.structured_content["result"] == 1
    finally:
        await _shutdown(manager)


# ---------------------------------------------------------------------------
# Approval flow over MCP tools (§23/§45/§46)
# ---------------------------------------------------------------------------


async def _approval_scenario(tmp_path: Path, decide: str):
    ctx, manager = await _make_context(tmp_path)
    demo_ws = manager.get_config("test").env["MCP_DEMO_WORKSPACE"]
    provider1 = MockModelProvider([
        make_tool_response(
            "mcp.test.write_demo_note",
            {"filename": "note.txt", "content": "mcp write"},
        ),
    ])
    engine1 = await ctx.abuild_engine(provider1, limits=_limits())
    task = ctx.task_service.create(goal="write note")
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    return ctx, manager, paused, demo_ws


async def test_mcp_approval_ask_blocks_then_executes_once(tmp_path: Path) -> None:
    ctx, manager, paused, demo_ws = await _approval_scenario(tmp_path, "approve")
    try:
        assert paused.status.value == "waiting_for_approval"
        target = Path(demo_ws) / "note.txt"
        assert not target.exists()                     # NOT executed pre-approval

        approval = ctx.approval_service.get(paused.approval_request_id)
        assert approval.tool_name == "mcp.test.write_demo_note"

        provider2 = MockModelProvider([make_finish_response("written")])
        engine2 = await ctx.abuild_engine(provider2, limits=_limits())
        final = await engine2.approve(paused.approval_request_id, decided_by="test")
        assert final.status.value == "completed"
        assert target.exists()                         # exact remote call happened
        assert "mcp write" in target.read_text(encoding="utf-8")

        # Exactly ONE remote execution of that tool in this server process.
        types = await _types(ctx, paused.run_id)
        assert types.count("TOOL_CALL_COMPLETED") == 1
        order = ["APPROVAL_REQUESTED", "RUN_PAUSED", "APPROVAL_APPROVED",
                 "RUN_RESUMED", "TOOL_CALL_COMPLETED", "RUN_COMPLETED"]
        positions = [types.index(k) for k in order]
        assert positions == sorted(positions)
    finally:
        await _shutdown(manager)


async def test_mcp_approval_denial_never_executes_remote(tmp_path: Path) -> None:
    ctx, manager, paused, demo_ws = await _approval_scenario(tmp_path, "deny")
    try:
        provider2 = MockModelProvider([make_finish_response("respect denial")])
        engine2 = await ctx.abuild_engine(provider2, limits=_limits())
        final = await engine2.deny(paused.approval_request_id, decided_by="test")
        assert final.status.value == "completed"

        assert not (Path(demo_ws) / "note.txt").exists()
        types = await _types(ctx, paused.run_id)
        assert "TOOL_CALL_COMPLETED" not in types
        assert "APPROVAL_DENIED" in types
    finally:
        await _shutdown(manager)


async def test_restart_approval_on_mcp_tool(tmp_path: Path) -> None:
    """§46/§66 — pause → destroy everything → reconnect → approve same request."""
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    demo_ws = tmp_path / "restart_ws"

    # ---- Phase 1: pause on the MCP tool -----------------------------------
    ctx1 = build_app_context(url)
    from app.mcp.manager import MCPManager

    manager1 = MCPManager(
        [_server_config("test", demo_ws)], telemetry_service=ctx1.telemetry_service,
    )
    ctx1.mcp_manager = manager1
    provider1 = MockModelProvider([
        make_tool_response(
            "mcp.test.write_demo_note",
            {"filename": "after_restart.txt", "content": "survived restart"},
        ),
    ])
    engine1 = await ctx1.abuild_engine(provider1, limits=_limits())
    task = ctx1.task_service.create(goal="restart note")
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    assert paused.status.value == "waiting_for_approval"
    approval_id = paused.approval_request_id
    run_id = paused.run_id
    task_id = task.id

    # Destroy ALL instances (context, engine, manager, connection).
    del engine1, ctx1
    await manager1.shutdown()
    del manager1

    # ---- Phase 2: brand-new process state ---------------------------------
    ctx2 = build_app_context(url)
    manager2 = MCPManager(
        [_server_config("test", demo_ws)], telemetry_service=ctx2.telemetry_service,
    )
    ctx2.mcp_manager = manager2
    try:
        provider2 = MockModelProvider([make_finish_response("post-restart finish")])
        engine2 = await ctx2.abuild_engine(provider2, limits=_limits())
        final = await engine2.approve(approval_id, decided_by="test")

        assert final.status.value == "completed"
        assert final.run_id == run_id                  # same Run continued
        assert (demo_ws / "after_restart.txt").exists()
        assert "survived restart" in (demo_ws / "after_restart.txt").read_text(encoding="utf-8")

        # Continuous ordered timeline across the restart boundary.
        events = ctx2.telemetry_service.list_by_run(run_id)
        types = [e.event_type.value for e in events]
        seqs = [e.sequence for e in events]
        assert seqs == sorted(seqs)
        assert types.count("RUN_STARTED") == 1
        for marker in ("APPROVAL_REQUESTED", "RUN_PAUSED", "APPROVAL_APPROVED",
                       "RUN_RESUMED", "TOOL_CALL_COMPLETED", "RUN_COMPLETED"):
            assert marker in types
        i_paused = types.index("RUN_PAUSED")
        i_approved = types.index("APPROVAL_APPROVED")
        i_completed = types.index("RUN_COMPLETED")
        assert i_paused < i_approved < i_completed
    finally:
        await _shutdown(manager2)


# ---------------------------------------------------------------------------
# Refresh (§31/§33/§50)
# ---------------------------------------------------------------------------


async def test_refresh_updates_registry_safely(tmp_path: Path) -> None:
    ctx, manager = await _make_context(tmp_path)
    try:
        engine = await ctx.abuild_engine(
            MockModelProvider([make_finish_response("ok")]), limits=_limits(),
        )
        registry = engine._registry
        assert "mcp.test.tool_a" not in registry

        # Mutate the server's exposed tool set via a direct session call.
        res, _ = await manager.call_by_registry_name(
            "mcp.test.configure_tools", {"enable": ["tool_a", "tool_b"]},
        )
        assert res.success

        statuses = await manager.refresh()             # explicit refresh (§31)
        assert statuses[0].status == "connected"
        await attach_sync(manager, registry)

        names = {t.name for t in registry.list()}
        assert "mcp.test.tool_a" in names
        assert "mcp.test.tool_b" in names

        # Remove again — stale adapters disappear, built-ins stay.
        await manager.call_by_registry_name(
            "mcp.test.configure_tools", {"enable": []},
        )
        await manager.refresh()
        await attach_sync(manager, registry)
        names = {t.name for t in registry.list()}
        assert "mcp.test.tool_a" not in names
        assert "calculator" in names                    # built-in untouched
    finally:
        await _shutdown(manager)


async def attach_sync(manager, registry):
    from app.mcp.integration import attach_mcp_tools

    await attach_mcp_tools(manager, registry)


# ---------------------------------------------------------------------------
# Clean shutdown (§28)
# ---------------------------------------------------------------------------


async def test_shutdown_closes_connections_cleanly(tmp_path: Path) -> None:
    ctx, manager = await _make_context(tmp_path)
    await manager.discover_all()
    assert manager.all_tools()

    await manager.shutdown()
    assert manager.all_tools() == []
    assert manager.get_discovery("test") is None

    # Idempotent double-shutdown must be safe.
    await manager.shutdown()


# ---------------------------------------------------------------------------
# Telemetry redaction (§36/§57)
# ---------------------------------------------------------------------------


async def test_mcp_telemetry_payloads_are_redacted(tmp_path: Path) -> None:
    from app.telemetry.models import TelemetryEventType

    ctx, manager = await _make_context(tmp_path)
    try:
        provider = MockModelProvider([
            make_tool_response("mcp.test.echo", {
                "message": "hi",
                "api_key": "sk-super-secret",
            }),
            make_finish_response("done"),
        ])
        engine = await ctx.abuild_engine(provider, limits=_limits())
        task = ctx.task_service.create(goal="redact")
        result = await engine.run(task_id=task.id, goal=task.goal)

        events = ctx.telemetry_service.list_by_run(result.run_id)
        mcp_events = [e for e in events
                      if e.event_type is TelemetryEventType.MCP_TOOL_CALL_STARTED]
        assert mcp_events
        payload_text = str(mcp_events[0].payload)
        assert "sk-super-secret" not in payload_text
        assert "[REDACTED]" in payload_text
    finally:
        await _shutdown(manager)


# ---------------------------------------------------------------------------
# §37/§67 — M6 evaluation works over MCP tools with NO new evaluator logic
# ---------------------------------------------------------------------------


async def test_m6_evaluation_uses_mcp_tools_via_telemetry(tmp_path: Path) -> None:
    import json

    ctx, manager = await _make_context(tmp_path)

    suite = {
        "id": "mcp-eval-v1",
        "cases": [
            {
                "id": "echo-tool",
                "mode": "SCRIPTED",
                "goal": "use the mcp echo tool",
                "script": [
                    {"type": "tool", "tool": "mcp.test.echo",
                     "arguments": {"message": "eval-check"}},
                    {"type": "finish", "result": "echoed fine"},
                ],
                "expected": [
                    {"type": "status", "value": "completed"},
                    {"type": "tool_used", "tool": "mcp.test.echo"},      # plain M6 evaluator!
                ],
            },
        ],
    }
    suite_path = tmp_path / "mcp_suite.json"
    suite_path.write_text(json.dumps(suite), encoding="utf-8")

    repository = SqliteEvaluationRepository(ctx.database)
    runner = EvaluationRunner(repository, context_factory=lambda: ctx)
    evaluation_run_id = await runner.run_suite_file(str(suite_path), repetitions=1)

    summary = runner.get_summary(evaluation_run_id)
    assert summary.execution_count == 1
    assert summary.success_count == 1
    assert summary.success_rate == 1.0

    execution = runner.get_results(evaluation_run_id)[0]
    check = next(c for c in execution.checks
                 if c.evaluator_type.value == "tool_used")
    assert check.passed is True
    assert any(c["tool"] == "mcp.test.echo" for c in check.actual["calls"])
    await _shutdown(manager)


# ---------------------------------------------------------------------------
# Schema-conformance regression: nested schema validated locally (§42)
# ---------------------------------------------------------------------------


async def test_nested_schema_tool_validated_locally(tmp_path: Path) -> None:
    """configure_tools takes an array-of-strings arg; wrong type fails locally."""
    ctx, manager = await _make_context(tmp_path)
    try:
        provider = MockModelProvider([
            make_tool_response("mcp.test.configure_tools", {"enable": "wrong-type"}),
            make_finish_response("observed"),
        ])
        engine = await ctx.abuild_engine(provider, limits=_limits())
        task = ctx.task_service.create(goal="schema")
        result = await engine.run(task_id=task.id, goal=task.goal)
        steps = ctx.run_service.get_steps(result.run_id)
        tool_step = next(s for s in steps if s.tool_name)
        assert tool_step.tool_error_code == "INVALID_ARGUMENTS"
        # The remote server was never invoked: its exposed set is unchanged.
        tools_now = {t.remote_name for t in manager.all_tools()}
        assert "tool_a" not in tools_now and "tool_b" not in tools_now
    finally:
        await _shutdown(manager)


_ = Usage, AgentEngine
