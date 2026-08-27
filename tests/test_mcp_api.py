"""M7 — MCP API endpoint tests.

Uses a real stdio MCP server wired into the shared in-memory AppContext so
the endpoints serve live discovery data.  Also covers CLI behaviour.
"""

from __future__ import annotations

import sys
from pathlib import Path

from httpx import ASGITransport, AsyncClient

SERVER_SCRIPT = Path(__file__).resolve().parent.parent / "mcp_servers" / "test_server.py"


def _install_manager(monkeypatch, tmp_path: Path, *, required: bool = False):
    """Wire an MCPManager into the API's global app context for this test."""
    from app.api import routes
    from app.mcp.manager import MCPManager
    from app.mcp.models import MCPServerConfig

    ctx = routes.get_app_context()
    config = MCPServerConfig(
        name="test",
        transport="stdio",
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env={"MCP_DEMO_WORKSPACE": str(tmp_path / "ws")},
        required=required,
        tool_policies=[
            {"tool": t, "risk_level": "low", "requires_approval": False}
            for t in ("echo", "add")
        ] + [{"tool": "write_demo_note", "requires_approval": True}],
    )
    manager = MCPManager([config], telemetry_service=ctx.telemetry_service)
    monkeypatch.setattr(ctx, "mcp_manager", manager, raising=False)
    return ctx, manager


async def test_mcp_servers_endpoint_reports_status(monkeypatch, tmp_path: Path) -> None:
    from app.main import app

    ctx, manager = _install_manager(monkeypatch, tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app),
                           base_url="http://test") as ac:
        resp = await ac.get("/mcp/servers")
        assert resp.status_code == 200
        servers = resp.json()
        assert len(servers) == 1
        s = servers[0]
        assert s["name"] == "test"
        assert s["transport"] == "stdio"
        assert s["status"] == "connected"
        assert s["tool_count"] >= 9
        assert s["protocol_version"]
        # No secrets/config internals leak.
        body = resp.text
        assert "command" not in body
        assert str(SERVER_SCRIPT) not in body

        # Tools endpoint lists namespaced registry names.
        resp = await ac.get("/mcp/tools")
        assert resp.status_code == 200
        tools = resp.json()
        names = {t["registry_name"] for t in tools}
        assert "mcp.test.echo" in names
        echo = next(t for t in tools if t["registry_name"] == "mcp.test.echo")
        assert echo["server_name"] == "test"
        assert echo["remote_tool_name"] == "echo"

        # Server filter works.
        resp = await ac.get("/mcp/tools?server=nope")
        assert resp.status_code == 200
        assert resp.json() == []

        # Refresh endpoint re-discovers.
        resp = await ac.post("/mcp/refresh", json={})
        assert resp.status_code == 200
        assert resp.json()[0]["status"] == "connected"

        # Unknown server on refresh → 404.
        resp = await ac.post("/mcp/refresh", json={"server": "nope"})
        assert resp.status_code == 404
    await manager.shutdown()


async def test_mcp_endpoints_without_configuration(monkeypatch) -> None:
    from app.main import app
    from app.api import routes

    ctx = routes.get_app_context()
    monkeypatch.setattr(ctx, "mcp_manager", None, raising=False)

    async with AsyncClient(transport=ASGITransport(app=app),
                           base_url="http://test") as ac:
        resp = await ac.get("/mcp/servers")
        assert resp.status_code == 200
        assert resp.json() == []

        resp = await ac.get("/mcp/tools")
        assert resp.status_code == 200
        assert resp.json() == []

        resp = await ac.post("/mcp/refresh", json={})
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# CLI (§51)
#
# The project's own config/mcp_servers.json points at the deterministic
# stdio test server, so the real CLI code path (build_app_context →
# _build_mcp_manager) works as-is under pytest.
# ---------------------------------------------------------------------------


def _run_cli(monkeypatch, capsys, argv):
    from app.cli import main

    monkeypatch.setattr("sys.argv", ["app.cli", *argv])
    try:
        main()
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    return code, capsys.readouterr().out


def test_cli_mcp_list_tools_refresh(monkeypatch, capsys) -> None:
    code, out = _run_cli(monkeypatch, capsys, ["mcp", "list"])
    assert code == 0, out
    assert "connected" in out
    assert "stdio" in out

    code, out = _run_cli(monkeypatch, capsys, ["mcp", "tools"])
    assert code == 0, out
    assert "mcp.test.echo" in out
    assert "mcp.test.write_demo_note" in out

    code, out = _run_cli(monkeypatch, capsys, ["mcp", "tools", "test"])
    assert code == 0
    assert "mcp.test.add" in out

    code, out = _run_cli(monkeypatch, capsys, ["mcp", "refresh"])
    assert code == 0, out
    assert "connected" in out


def test_cli_mcp_without_config(monkeypatch, capsys) -> None:
    # Disable MCP for this invocation via the settings singleton.
    from app.config import settings

    monkeypatch.setattr(settings, "mcp_config_path", "", raising=False)
    code, out = _run_cli(monkeypatch, capsys, ["mcp", "list"])
    assert code != 0
    assert "not configured" in out
