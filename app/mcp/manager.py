"""MCPManager — server lifecycle, discovery cache, refresh, call routing.

Responsibilities (kept deliberately small):

* hold configured servers (typed ``MCPServerConfig``)
* own one :class:`MCPClient` per enabled server
* discover tools (with a process-local cache) and emit supplemental M5
  telemetry events around discovery
* route calls by registry name (``mcp.<server>.<tool>``)
* explicit ``refresh()`` — no continuous polling in M7

Degraded-startup semantics (§29/§30): an optional server that fails to
connect is recorded as degraded and Huginn keeps running; a *required*
server failure raises :class:`MCPConnectionError` to the caller of
:meth:`discover_all`.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from app.mcp.client import SDKMCPClient
from app.mcp.errors import MCPConfigError, MCPConnectionError
from app.mcp.models import (
    MCPServerConfig,
    MCPServerStatus,
    MCPToolCallResult,
    MCPToolDefinition,
)
from app.telemetry.models import TelemetryEventType

logger = logging.getLogger("huginn.mcp")


class MCPManager:
    """Owns all configured MCP servers for one Huginn process."""

    def __init__(
        self,
        servers: list[MCPServerConfig],
        telemetry_service=None,
        client_factory: Optional[Callable[[MCPServerConfig], object]] = None,
    ) -> None:
        self._configs: dict[str, MCPServerConfig] = {s.name: s for s in servers}
        if len(self._configs) != len(servers):
            raise MCPConfigError("duplicate MCP server names in configuration")
        self._telemetry = telemetry_service
        self._client_factory = client_factory or (lambda c: SDKMCPClient(c))
        # name -> {"client": ..., "discovery": MCPDiscoveryInfo | None}
        self._clients: dict[str, dict] = {}

    # ------------------------------------------------------------ properties

    @property
    def server_names(self) -> list[str]:
        return list(self._configs.keys())

    def get_config(self, name: str) -> MCPServerConfig:
        return self._configs[name]

    def _client_for(self, name: str):
        entry = self._clients.get(name)
        return entry["client"] if entry else None

    # ------------------------------------------------------------- telemetry

    def _emit(self, event_type: TelemetryEventType, **kwargs) -> None:
        if self._telemetry is None:
            return
        from app.telemetry.context import get_run_correlation
        from app.telemetry.models import TelemetryEvent

        task_id, run_id, step_number = get_run_correlation()
        kwargs.pop("task_id", None)
        kwargs.pop("run_id", None)
        kwargs.pop("step_number", None)
        try:
            self._telemetry.record(
                TelemetryEvent(
                    event_type=event_type,
                    task_id=task_id,
                    run_id=run_id,
                    step_number=step_number,
                    **kwargs,
                )
            )
        except Exception:  # noqa: BLE001 — telemetry must never break MCP
            logger.debug("telemetry emission failed", exc_info=True)

    # ------------------------------------------------------------- lifecycle

    async def connect_server(self, name: str) -> MCPServerStatus:
        """Connect + discover one server.  Raises only on unknown name."""
        config = self.get_config(name)

        if not config.enabled:
            return self._status_for(config, status="disabled")

        client = self._client_for(name)
        if client is None:
            client = self._client_factory(config)
            self._clients[name] = {"client": client, "discovery": None}

        self._emit(
            TelemetryEventType.MCP_SERVER_DISCOVERY_STARTED,
            success=True,
            payload={"server_name": name, "transport": config.transport.value},
        )

        started = time.monotonic()
        try:
            await client.connect()
            discovery = await self._discover_into(name, client, started)
        except Exception as exc:  # noqa: BLE001 — degraded-state capture
            latency_ms = (time.monotonic() - started) * 1000.0
            error_text = f"{type(exc).__name__}: {exc}"
            self._emit(
                TelemetryEventType.MCP_SERVER_DISCOVERY_FAILED,
                success=False,
                duration_ms=latency_ms,
                error_code="MCP_DISCOVERY_FAILED",
                payload={
                    "server_name": name,
                    "transport": config.transport.value,
                    "error_message": error_text[:500],
                },
            )
            logger.warning(
                "MCP server %r unavailable (%s)%s",
                name, error_text,
                " — REQUIRED" if config.required else "",
            )
            if config.required:
                raise
            return self._status_for(config, status="failed", last_error=error_text[:300])

        self._emit(
            TelemetryEventType.MCP_SERVER_DISCOVERY_COMPLETED,
            success=True,
            duration_ms=discovery.latency_ms,
            payload={
                "server_name": name,
                "transport": config.transport.value,
                "protocol_version": discovery.protocol_version,
                "tool_count": len(discovery.tools),
                "tool_names": [t.registry_name for t in discovery.tools],
            },
        )
        return self._status_for(config)

    async def discover_all(self) -> list[MCPServerStatus]:
        """Connect/discover every enabled server; optional failures degrade."""
        statuses: list[MCPServerStatus] = []
        for name in self.server_names:
            statuses.append(await self.connect_server(name))
        return statuses

    async def refresh(self, name: str | None = None) -> list[MCPServerStatus]:
        """Explicit re-discovery (§31): one server or all enabled servers.

        Refresh re-runs ``list_tools`` against the live connection when
        possible, otherwise reconnects.
        """
        targets = (
            [name] if name is not None else [
                n for n in self.server_names if self._configs[n].enabled
            ]
        )
        statuses: list[MCPServerStatus] = []
        for target in targets:
            client = self._client_for(target)
            if client is not None and client.connected:
                started = time.monotonic()
                try:
                    await self._discover_into(target, client, started)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("refresh failed for %r: %r", target, exc)
                    statuses.append(
                        self._status_for(
                            self.get_config(target), status="degraded",
                            last_error=f"{type(exc).__name__}: {exc}"[:300],
                        )
                    )
                    continue
                statuses.append(self._status_for(self.get_config(target)))
            else:
                statuses.append(await self.connect_server(target))
        return statuses

    async def shutdown(self) -> None:
        """Close every client cleanly (stdio children terminated)."""
        for name, entry in list(self._clients.items()):
            try:
                await entry["client"].close()
            except Exception:  # noqa: BLE001 — best-effort shutdown
                logger.debug("error closing %r", name, exc_info=True)
        self._clients.clear()

    # -------------------------------------------------------------- discovery

    async def _discover_into(self, name: str, client, started_mono: float):
        tools, protocol_version, server_info = await client.discover()
        latency_ms = (time.monotonic() - started_mono) * 1000.0
        from app.mcp.models import MCPDiscoveryInfo

        discovery = MCPDiscoveryInfo(
            server_name=name,
            protocol_version=protocol_version,
            server_info=server_info,
            tools=tools,
            discovered_at=datetime.now(tz=timezone.utc),
            latency_ms=latency_ms,
        )
        self._clients[name]["discovery"] = discovery
        return discovery

    def get_discovery(self, name: str):
        entry = self._clients.get(name)
        return entry["discovery"] if entry else None

    def all_tools(self) -> list[MCPToolDefinition]:
        out: list[MCPToolDefinition] = []
        for name in self.server_names:
            d = self.get_discovery(name)
            if d is not None:
                out.extend(d.tools)
        return out

    # --------------------------------------------------------------- routing

    def resolve_registry_name(self, registry_name: str) -> tuple[MCPServerConfig, MCPToolDefinition]:
        """Map ``mcp.<server>.<tool>`` back to its server + definition.

        When the name belongs to a *known* server namespace but no discovery
        is live (e.g. the connection was shut down), raise
        :class:`MCPConnectionError` so callers observe a retryable transport
        failure instead of an unknown-tool error.
        """
        for definition in self.all_tools():
            if definition.registry_name == registry_name:
                return self._configs[definition.server_name], definition
        parts = registry_name.split(".", 2)
        if len(parts) == 3 and parts[0] == "mcp":
            namespace = parts[1]
            for config in self._configs.values():
                if config.namespace == namespace:
                    if not config.enabled:
                        from app.mcp.errors import MCPToolNotFoundError

                        raise MCPToolNotFoundError(
                            f"tool {registry_name!r} belongs to disabled "
                            f"server {config.name!r}"
                        )
                    raise MCPConnectionError(
                        f"MCP server {config.name!r} is not connected"
                    )
        raise KeyError(registry_name)

    async def call_by_registry_name(
        self, registry_name: str, arguments: dict
    ) -> tuple[MCPToolCallResult, MCPToolDefinition]:
        _, definition = self.resolve_registry_name(registry_name)
        client = self._require_connected(definition.server_name)
        result = await client.call_tool(definition.remote_name, arguments)
        return result, definition

    def _require_connected(self, server_name: str):
        client = self._client_for(server_name)
        if client is None or not client.connected:
            raise MCPConnectionError(
                f"MCP server {server_name!r} is not connected"
            )
        return client

    # ----------------------------------------------------------------- status

    def _status_for(
        self,
        config: MCPServerConfig,
        status: str | None = None,
        last_error: str | None = None,
    ) -> MCPServerStatus:
        client = self._client_for(config.name)
        discovery = self.get_discovery(config.name)

        resolved_status = status
        if resolved_status is None:
            if not config.enabled:
                resolved_status = "disabled"
            elif discovery is not None:
                connected = client.connected if client else False
                resolved_status = "connected" if connected else "degraded"
            else:
                resolved_status = "degraded"

        return MCPServerStatus(
            name=config.name,
            transport=config.transport,
            enabled=config.enabled,
            required=config.required,
            status=resolved_status,  # type: ignore[arg-type]
            tool_count=len(discovery.tools) if discovery else 0,
            protocol_version=discovery.protocol_version if discovery else None,
            server_info=discovery.server_info if discovery else None,
            last_discovered_at=discovery.discovered_at if discovery else None,
            discovery_latency_ms=(
                round(discovery.latency_ms, 3) if discovery else None
            ),
            last_error=last_error or (discovery.error if discovery else None),
        )


_ = Optional
