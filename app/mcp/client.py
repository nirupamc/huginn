"""MCP client abstraction — the SDK boundary.

``MCPClient`` is Huginn's neutral protocol; ``SDKMCPClient`` is the only
module that touches the official MCP Python SDK.  Everything upstream
(manager, adapter, runtime) depends solely on :class:`MCPClient`.

Connection model: the transport + session contexts are ENTERED inside one
dedicated background task and EXITED in that same task on ``close()`` —
anyio context managers must not be exited from a different task.  Tool
calls/discovery are proxied to the live session from any task.

Timeouts (§22): two independent layers —

* **client-level** ``timeout_seconds`` (per-request ``read_timeout_seconds``
  inside the SDK; also bounds discovery),
* **ToolExecutor-level** per-tool/global timeout which remains authoritative
  for agent runs.  Neither layer can hang indefinitely.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional, Protocol

from app.mcp.errors import (
    MCPConnectionClosedError,
    MCPConnectionError,
    MCPTimeoutError,
    MCPToolNotFoundError,
)
from app.mcp.models import (
    MCPServerConfig,
    MCPToolCallResult,
    MCPToolDefinition,
)

logger = logging.getLogger("huginn.mcp")

# Cancellation/timeouts must propagate untouched so the ToolExecutor's
# authoritative timeout mapping (TIMEOUT) still applies (§22).
_PASSTHROUGH_EXCEPTIONS: tuple[type[BaseException], ...] = (
    asyncio.CancelledError,
    asyncio.TimeoutError,
    TimeoutError,
)


def _passthrough(exc: BaseException) -> bool:
    return isinstance(exc, _PASSTHROUGH_EXCEPTIONS)


class MCPClient(Protocol):
    """Huginn-neutral MCP client contract."""

    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    @property
    def connected(self) -> bool: ...
    async def discover(self) -> tuple[list[MCPToolDefinition], str | None, str | None]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPToolCallResult: ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _unwrap_exception(exc: BaseException) -> BaseException:
    """Reduce an ExceptionGroup to its first sub-exception (recursively)."""
    if isinstance(exc, BaseExceptionGroup):
        subs = exc.exceptions
        if subs:
            return _unwrap_exception(subs[0])
    return exc


def _reraise_cancellation_if_present(exc: BaseException) -> None:
    """Re-raise bare cancellation/timeouts hiding inside exception groups."""
    stack = [exc]
    while stack:
        current = stack.pop()
        if _passthrough(current):
            raise current
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)


def _classify_transport_error(exc: BaseException) -> Exception:
    exc = _unwrap_exception(exc)
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, asyncio.TimeoutError) or type(exc).__name__ == "TimeoutError":
        return MCPTimeoutError(f"MCP operation timed out: {text}")
    lowered = text.lower()
    if any(marker in lowered for marker in ("timed out", "timeout")):
        return MCPTimeoutError(f"MCP operation timed out: {text}")
    if any(
        marker in lowered
        for marker in (
            "closedresource", "broken resource", "connection closed",
            "process exit", "end of stream", "connect error", "refused",
            "unreachable", "broken pipe", "not connected", "cancelled",
        )
    ):
        return MCPConnectionError(f"MCP connection failure: {text}")
    return MCPConnectionError(f"MCP transport error: {text}")


# ---------------------------------------------------------------------------
# SDK-backed implementation
# ---------------------------------------------------------------------------


class SDKMCPClient:
    """Official-SDK-backed :class:`MCPClient` for stdio / Streamable HTTP."""

    def __init__(self, config: MCPServerConfig) -> None:
        self._config = config
        self._session: Any = None            # mcp.ClientSession (SDK type)
        self._protocol_version: str | None = None
        self._server_info: str | None = None
        self._task: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._setup_error: BaseException | None = None

    # ------------------------------------------------------------ properties

    @property
    def connected(self) -> bool:
        return self._session is not None and self._ready.is_set() and not self._stop.is_set()

    @property
    def protocol_version(self) -> str | None:
        return self._protocol_version

    @property
    def server_info(self) -> str | None:
        return self._server_info

    # ------------------------------------------------------------- lifecycle

    async def connect(self) -> None:
        if self.connected or (self._task is not None and not self._task.done()):
            await self._wait_ready()
            return

        self._stop.clear()
        self._ready.clear()
        self._setup_error = None
        self._task = asyncio.create_task(
            self._run(), name=f"mcp-client-{self._config.name}"
        )
        await self._wait_ready()

    async def _wait_ready(self) -> None:
        ready_wait = asyncio.ensure_future(self._ready.wait())
        # Shield the connection task: if readiness wins the race, cancelling
        # the losing waiter must NOT cancel the connection itself.
        task_wait = (
            asyncio.ensure_future(asyncio.shield(self._task))
            if self._task is not None
            else asyncio.ensure_future(asyncio.sleep(0))
        )
        done, pending = await asyncio.wait(
            {ready_wait, task_wait}, return_when=asyncio.FIRST_COMPLETED
        )
        for p in pending:
            p.cancel()
        if self._setup_error is not None:
            # A fast-failing task sets _ready in its finally-block cleanup;
            # readiness must never mask the real setup error.
            raise _classify_transport_error(self._setup_error)
        if self._ready.is_set():
            return
        raise MCPConnectionError(
            f"MCP server {self._config.name!r} ended before becoming ready"
        )

    async def close(self) -> None:
        self._stop.set()
        task = self._task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=10.0)
            except asyncio.TimeoutError:
                logger.warning(
                    "MCP client %r did not shut down within 10s; cancelling",
                    self._config.name,
                )
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
        self._task = None
        self._session = None
        self._ready.clear()

    async def _run(self) -> None:
        """Enter transport + session contexts; serve until stopped."""
        from mcp import ClientSession

        try:
            if self._config.transport.value == "stdio":
                async with self._stdio_streams() as streams:
                    read_stream, write_stream = streams
                    async with ClientSession(
                        read_stream,
                        write_stream,
                        read_timeout_seconds=self._config.timeout_seconds,
                        client_info=self._client_info(),
                    ) as session:
                        await self._serve(session)
            else:
                async with self._http_streams() as streams:
                    read_stream, write_stream = streams
                    async with ClientSession(
                        read_stream,
                        write_stream,
                        read_timeout_seconds=self._config.timeout_seconds,
                        client_info=self._client_info(),
                    ) as session:
                        await self._serve(session)
        except BaseException as exc:  # noqa: BLE001 — surfaced via _wait_ready
            # Don't log warning for expected cancellation during shutdown
            is_shutdown_cancel = isinstance(exc, asyncio.CancelledError) and self._stop.is_set()
            if not self._stop.is_set() and not is_shutdown_cancel:
                self._setup_error = exc
                logger.warning(
                    "MCP client %r failed", self._config.name, exc_info=True
                )
        finally:
            self._ready.set()   # unblock waiters in every path

    @staticmethod
    def _client_info():
        from mcp.types import Implementation

        return Implementation(name="huginn", version="0.1.0")

    async def _serve(self, session: Any) -> None:
        init = await session.initialize()
        self._protocol_version = init.protocol_version
        info = getattr(init, "server_info", None)
        self._server_info = getattr(info, "name", None) if info else None
        self._session = session
        self._ready.set()
        await self._stop.wait()

    def _stdio_streams(self):
        from mcp.client.stdio import StdioServerParameters, stdio_client

        assert self._config.command is not None
        params = StdioServerParameters(
            command=self._config.resolved_command,  # type: ignore[arg-type]
            args=list(self._config.args),
            env=dict(self._config.env) or None,   # None → SDK minimal safe env
            cwd=self._config.cwd,
        )
        return stdio_client(params)

    def _http_streams(self):
        from mcp.client.streamable_http import (
            create_mcp_http_client,
            streamable_http_client,
        )

        http_client = None
        if self._config.headers:
            # Headers (incl. credentials) go to the HTTP client only — never
            # logged or persisted raw.
            http_client = create_mcp_http_client(headers=dict(self._config.headers))
        return streamable_http_client(
            self._config.url,  # type: ignore[arg-type]
            http_client=http_client,
        )

    # ------------------------------------------------------------- operations

    async def discover(
        self,
    ) -> tuple[list[MCPToolDefinition], str | None, str | None]:
        session = self._require_session()
        try:
            result = await session.list_tools()
        except _PASSTHROUGH_EXCEPTIONS:
            raise
        except BaseException as exc:  # noqa: BLE001
            _reraise_cancellation_if_present(exc)
            raise _classify_transport_error(exc) from exc

        tools = [
            MCPToolDefinition(
                server_name=self._config.name,
                remote_name=tool.name,
                registry_name=self._config.registry_tool_name(tool.name),
                description=tool.description or "",
                input_schema=tool.input_schema or {"type": "object"},
                annotations=(
                    tool.annotations.model_dump(exclude_none=True)
                    if tool.annotations else {}
                ),
                read_only_hint=getattr(tool.annotations, "read_only_hint", None),
                destructive_hint=getattr(tool.annotations, "destructive_hint", None),
            )
            for tool in result.tools
        ]
        return tools, self.protocol_version, self.server_info

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPToolCallResult:
        session = self._require_session()
        try:
            result = await session.call_tool(
                name, arguments=arguments,
                read_timeout_seconds=self._config.timeout_seconds,
            )
        except _PASSTHROUGH_EXCEPTIONS:
            raise
        except BaseException as exc:  # noqa: BLE001
            _reraise_cancellation_if_present(exc)
            raise _classify_transport_error(exc) from exc

        kind = getattr(result, "result_type", "complete")
        if kind == "input_required":
            # MRTR flows are explicitly out of M7 scope (§60): normalise as a
            # deterministic unsupported outcome rather than exploding scope.
            return MCPToolCallResult(
                success=False,
                is_error=True,
                result_kind="input_required",
                error_message=(
                    "Remote tool requested additional user input "
                    "(input-required flow) — not supported by this Huginn build"
                ),
            )

        content_parts: list[str] = []
        for block in getattr(result, "content", []) or []:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                content_parts.append(block.text)
            elif block_type == "resource_link":
                content_parts.append(f"[resource] {getattr(block, 'uri', '')}")
            elif block_type == "image":
                alt = getattr(block, "mimeType", "") or "image"
                content_parts.append(f"[image: {alt}]")
            elif block_type == "audio":
                alt = getattr(block, "mimeType", "") or "audio"
                content_parts.append(f"[audio: {alt}]")
            else:
                content_parts.append(f"[{block_type or 'unknown'} content]")

        is_error = bool(getattr(result, "is_error", False))
        structured = getattr(result, "structured_content", None)

        return MCPToolCallResult(
            success=not is_error,
            text_parts=content_parts,
            structured_content=structured,
            is_error=is_error,
            error_message="\n".join(content_parts) if is_error else None,
            result_kind="complete",
        )

    async def ensure_tool_exists(self, remote_name: str) -> None:
        tools, _, _ = await self.discover()
        if not any(t.remote_name == remote_name for t in tools):
            raise MCPToolNotFoundError(
                f"tool {remote_name!r} not exposed by server {self._config.name!r}"
            )

    def _require_session(self) -> Any:
        if not self.connected:
            raise MCPConnectionClosedError(
                f"MCP server {self._config.name!r} is not connected"
            )
        return self._session
