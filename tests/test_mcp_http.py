"""M7 — Streamable HTTP transport acceptance tests (§41).

Runs the local test MCP server over the modern Streamable HTTP transport
(no legacy SSE) as a child process and exercises connect → discover → call
through Huginn's MCP client/manager/adapter stack.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.persistence.context import build_app_context
from app.runtime.limits import RuntimeLimits

SERVER_SCRIPT = (
    Path(__file__).resolve().parent.parent / "mcp_servers" / "http_test_server.py"
)


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class _HTTPServer:
    def __init__(self, port: int, workspace: Path) -> None:
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.env_extra = {"MCP_DEMO_WORKSPACE": str(workspace)}

    def start(self) -> None:
        import os

        env = dict(os.environ)
        env.update(self.env_extra)
        self.proc = subprocess.Popen(
            [sys.executable, str(SERVER_SCRIPT), "--port", str(self.port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                sock = socket.socket()
                sock.settimeout(1)
                sock.connect(("127.0.0.1", self.port))
                sock.close()
                return
            except OSError:
                time.sleep(0.3)
        raise RuntimeError("HTTP MCP test server did not become ready")

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.proc.kill()
            self.proc = None


@pytest.fixture()
def http_server(tmp_path: Path):
    server = _HTTPServer(_free_port(), tmp_path / "ws")
    server.start()
    try:
        yield server
    finally:
        server.stop()


async def _make_context(tmp_path: Path, url: str):
    from app.mcp.manager import MCPManager
    from app.mcp.models import MCPServerConfig

    url_ = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url_)
    config = MCPServerConfig(
        name="remote",
        transport="streamable_http",
        url=url,
        timeout_seconds=20,
        tool_policies=[
            {"tool": t, "risk_level": "low", "requires_approval": False}
            for t in ("echo", "add", "get_project_info")
        ],
    )
    manager = MCPManager([config], telemetry_service=ctx.telemetry_service)
    ctx.mcp_manager = manager
    return ctx, manager


async def _shutdown(manager) -> None:
    if manager is not None:
        await manager.shutdown()


async def test_streamable_http_discover_and_call(tmp_path: Path, http_server) -> None:
    from tests.fakes import make_finish_response, make_tool_response

    url = f"http://127.0.0.1:{http_server.port}/mcp"
    ctx, manager = await _make_context(tmp_path, url)
    try:
        statuses = await manager.discover_all()
        assert statuses[0].status == "connected"
        assert statuses[0].transport.value == "streamable_http"
        assert statuses[0].protocol_version
        assert statuses[0].tool_count >= 2

        engine = await ctx.abuild_engine(
            MockModelProvider([
                make_tool_response("mcp.remote.echo", {"message": "over-http"}),
                make_finish_response("done"),
            ]),
            limits=RuntimeLimits(max_steps=5, model_timeout_seconds=15,
                                 tool_timeout_seconds=15),
        )
        task = ctx.task_service.create(goal="http echo")
        result = await engine.run(task_id=task.id, goal=task.goal)
        assert result.status.value == "completed"

        types = [e.event_type.value
                 for e in ctx.telemetry_service.list_by_run(result.run_id)]
        assert types.count("TOOL_CALL_COMPLETED") == 1
        assert "MCP_TOOL_CALL_COMPLETED" in types
    finally:
        await _shutdown(manager)


async def test_streamable_http_add_and_refresh(tmp_path: Path, http_server) -> None:
    url = f"http://127.0.0.1:{http_server.port}/mcp"
    ctx, manager = await _make_context(tmp_path, url)
    try:
        await manager.discover_all()
        assert "mcp.remote.tool_a" not in {t.registry_name for t in manager.all_tools()}

        # Mutate the server-side exposed set, then explicit refresh.
        res, _ = await manager.call_by_registry_name(
            "mcp.remote.configure_tools", {"enable": ["tool_a"]},
        )
        assert res.success
        statuses = await manager.refresh()
        assert statuses[0].status == "connected"
        assert "mcp.remote.tool_a" in {t.registry_name for t in manager.all_tools()}
    finally:
        await _shutdown(manager)


async def test_http_unreachable_server_degrades(tmp_path: Path) -> None:
    """Optional remote server that is offline → degraded startup, no crash."""
    port = _free_port()   # nothing listening here
    url = f"http://127.0.0.1:{port}/mcp"
    ctx, manager = await _make_context(tmp_path, url)
    try:
        statuses = await manager.discover_all()
        assert statuses[0].status == "failed"
        assert statuses[0].last_error

        engine = await ctx.abuild_engine(
            MockModelProvider([make_finish_response("still fine")]),
            limits=RuntimeLimits(max_steps=3, model_timeout_seconds=5,
                                 tool_timeout_seconds=5),
        )
        task = ctx.task_service.create(goal="degraded")
        result = await engine.run(task_id=task.id, goal=task.goal)
        assert result.status.value == "completed"
    finally:
        await _shutdown(manager)


from tests.fakes import MockModelProvider, make_finish_response  # noqa: E402
