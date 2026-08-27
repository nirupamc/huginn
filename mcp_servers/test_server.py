"""Deterministic local MCP test server (stdio) for Huginn M7 tests/demos.

Exposes harmless tools only — no shell access, no network egress:

* ``echo``             — returns the input message
* ``add``              — adds two numbers
* ``get_project_info`` — returns deterministic structured data
* ``write_demo_note``  — writes ONLY inside the directory given by the
                         ``MCP_DEMO_WORKSPACE`` environment variable;
                         carries an advisory destructive hint, and Huginn's
                         LOCAL policy marks it requires-approval (§24/§25)
* ``fail_once``        — fails on the first call per process, succeeds
                         afterwards (controlled transient failure for
                         retry testing)
* ``slow_tool``        — sleeps ``seconds`` (timeout testing)
* ``invocation_counter`` / ``reset_invocations`` — count remote executions
                         of tracked tools so tests can prove invalid
                         arguments never reach the server
* ``configure_tools``  — mutate which of tool_a/tool_b this process
                         exposes (discovery-refresh testing)

Run: python mcp_servers/test_server.py
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server import MCPServer

mcp = MCPServer("huginn-mcp-test")

STATE = {
    "fail_once_called": False,
    "invocations": 0,
    "extra_tools": [],   # subset of {"tool_a", "tool_b"} currently exposed
}

TRACKED_TOOLS = {"add", "write_demo_note", "tool_a", "tool_b"}


def _tracked(fn):
    """Count remote executions of side-effecting/probe tools."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        STATE["invocations"] += 1
        return fn(*args, **kwargs)

    return wrapper


@mcp.tool(description="Search demo workspace filenames; returns matches for a substring.")
@_tracked
def search(query: str) -> list[str]:
    workspace = os.environ.get("MCP_DEMO_WORKSPACE")
    if not workspace:
        return ["ERROR: MCP_DEMO_WORKSPACE is not configured"]
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=True)
    return sorted(
        p.name for p in root.iterdir()
        if p.is_file() and query.lower() in p.name.lower()
    )


@mcp.tool(description="Read a text file from the demo workspace (remote MCP twin of a built-in name).")
def read_file(path: str) -> str:
    workspace = os.environ.get("MCP_DEMO_WORKSPACE")
    if not workspace:
        return "ERROR: MCP_DEMO_WORKSPACE is not configured"
    root = Path(workspace).resolve()
    target = (root / path).resolve()
    if not str(target).startswith(str(root)):
        return "ERROR: path escapes demo workspace"
    if not target.exists():
        return f"ERROR: file not found: {path}"
    return target.read_text(encoding="utf-8")


@mcp.tool(description="Echo a message back unchanged.")
def echo(message: str) -> str:
    return message


@mcp.tool(description="Add two numbers and return the sum.")
@_tracked
def add(a: float, b: float) -> float:
    return a + b


@mcp.tool(description="Return deterministic project information as structured data.")
def get_project_info() -> dict:
    return {
        "project": "huginn",
        "milestone": "m7",
        "tools_available": ["echo", "add", "get_project_info"],
    }


@mcp.tool(
    description=(
        "Write a note file inside the demo workspace. Side-effecting: "
        "creates or overwrites a text file."
    ),
    annotations={"destructive_hint": True},
)
@_tracked
def write_demo_note(filename: str, content: str) -> str:
    workspace = os.environ.get("MCP_DEMO_WORKSPACE")
    if not workspace:
        return "ERROR: MCP_DEMO_WORKSPACE is not configured"
    root = Path(workspace).resolve()
    target = (root / filename).resolve()
    if not str(target).startswith(str(root)):
        return "ERROR: path escapes demo workspace"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"wrote {target.name} ({len(content)} chars)"


@mcp.tool(description="Fails on the first call in this process, then succeeds.")
def fail_once(message: str) -> str:
    if not STATE["fail_once_called"]:
        STATE["fail_once_called"] = True
        raise RuntimeError("transient failure: first call always fails")
    return f"succeeded after retry: {message}"


@mcp.tool(description="Sleeps for the given number of seconds (max 120).")
async def slow_tool(seconds: float) -> str:
    import anyio

    seconds = min(max(seconds, 0.0), 120.0)
    await anyio.sleep(seconds)
    return f"slept {seconds}s"


@mcp.tool(description="How many times have tracked tools run in this process?")
def invocation_counter() -> int:
    return STATE["invocations"]


@mcp.tool(description="Reset the remote invocation counter to zero.")
def reset_invocations() -> int:
    STATE["invocations"] = 0
    return 0


@mcp.tool(description="Enable optional probe tools; returns the enabled set.")
def configure_tools(enable: list[str]) -> list[str]:
    allowed = {"tool_a", "tool_b"}
    STATE["extra_tools"] = [t for t in enable if t in allowed]
    return list(STATE["extra_tools"])


@mcp.tool(description="Optional probe tool A (visible only when configured).")
@_tracked
def tool_a() -> str:
    _ = STATE
    return "tool_a result"


@mcp.tool(description="Optional probe tool B (visible only when configured).")
@_tracked
def tool_b() -> str:
    _ = STATE
    return "tool_b result"


# ---------------------------------------------------------------------------
# Dynamic visibility for refresh testing: hide tool_a/tool_b unless they are
# currently configured via configure_tools.
# ---------------------------------------------------------------------------

_original_list_tools = mcp.list_tools


async def _filtered_list_tools() -> list:
    tools = await _original_list_tools()
    extras = set(STATE["extra_tools"])
    return [t for t in tools if t.name not in ("tool_a", "tool_b") or t.name in extras]


mcp.list_tools = _filtered_list_tools  # type: ignore[method-assign]


if __name__ == "__main__":
    mcp.run("stdio")
