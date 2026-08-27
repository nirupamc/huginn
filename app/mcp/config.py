"""MCP server configuration loading and validation.

Configuration lives in a version-controlled JSON file
(``config/mcp_servers.json`` by default; override via
``HUGINN_MCP_CONFIG``).  Secrets are never written inline: string values may
reference environment variables with ``${VAR_NAME}``, substituted at load
time.  Substituted values are used for connections only — they are never
logged or persisted (headers/credentials pass through M5-style redaction if
they ever reach telemetry payloads).

Validation fails clearly *before* any server is used (§54): duplicate
names, unsupported transports, missing stdio fields, malformed URLs.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Optional

from app.mcp.errors import MCPConfigError
from app.mcp.models import MCPServerConfig, MCPTransport

logger = logging.getLogger("huginn.mcp")

DEFAULT_CONFIG_PATH = Path("config/mcp_servers.json")

_ENV_REF = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_ENV_REF_ANYWHERE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

SUPPORTED_TRANSPORTS = {t.value for t in MCPTransport}


def _substitute_str(value: str) -> str:
    """Substitute ``${VAR}`` references from the process environment.

    References to unset variables resolve to ``""`` — allowing optional
    credentials to be absent without breaking configuration loading.
    """

    def _replace(match: re.Match[str]) -> str:
        return os.environ.get(match.group(1), "")

    return _ENV_REF_ANYWHERE.sub(_replace, value)


def _substitute_deep(value: Any) -> Any:
    if isinstance(value, str):
        return _substitute_str(value)
    if isinstance(value, dict):
        return {k: _substitute_deep(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_deep(v) for v in value]
    return value


def validate_config_data(data: Any) -> list[MCPServerConfig]:
    """Validate raw parsed config data into typed server configs.

    Raises :class:`MCPConfigError` with an aggregated message on any problem.
    """
    if not isinstance(data, dict):
        raise MCPConfigError("MCP config root must be a JSON object")

    unknown_top = set(data.keys()) - {"version", "servers"}
    if unknown_top:
        raise MCPConfigError(f"unknown top-level keys: {sorted(unknown_top)}")

    raw_servers = data.get("servers", [])
    if not isinstance(raw_servers, list):
        raise MCPConfigError("'servers' must be a list")

    configs: list[MCPServerConfig] = []
    problems: list[str] = []
    seen_names: set[str] = set()

    for i, raw in enumerate(raw_servers):
        if not isinstance(raw, dict):
            problems.append(f"servers[{i}] must be an object")
            continue

        transport_value = raw.get("transport")
        if transport_value not in SUPPORTED_TRANSPORTS:
            problems.append(
                f"servers[{i}] ({raw.get('name', '?')!r}): unsupported transport "
                f"{transport_value!r}; supported: {sorted(SUPPORTED_TRANSPORTS)}"
            )
            continue

        name = raw.get("name")
        if not name or not str(name).strip():
            problems.append(f"servers[{i}]: 'name' is required")
            continue
        name = str(name).strip()
        if name in seen_names:
            problems.append(f"servers[{i}]: duplicate server name {name!r}")
            continue
        seen_names.add(name)

        try:
            config = MCPServerConfig.model_validate(_substitute_deep(raw))
            config.validate_semantics()
        except Exception as exc:  # pydantic + semantic errors → clear message
            problems.append(f"servers[{i}] ({name!r}): {exc}")
            continue

        # Per-tool policy sanity: policies reference known remote tools only
        # by name; duplicates within one server are a config error.
        policy_tools = [p.tool for p in config.tool_policies]
        dupes = sorted({t for t in policy_tools if policy_tools.count(t) > 1})
        if dupes:
            problems.append(
                f"server {name!r}: duplicate tool_policies entries for {dupes}"
            )
            continue

        configs.append(config)

    if problems:
        raise MCPConfigError("; ".join(problems))

    # Unique namespacing guarantee: distinct servers must produce distinct
    # namespace fragments so mcp.<server>.<tool> can never collide silently.
    namespaces: dict[str, str] = {}
    for cfg in configs:
        ns = cfg.namespace
        if ns in namespaces and namespaces[ns] != cfg.name:
            raise MCPConfigError(
                f"servers {namespaces[ns]!r} and {cfg.name!r} both sanitise to "
                f"namespace {ns!r} — rename one server"
            )
        namespaces[ns] = cfg.name

    return configs


def load_mcp_config(path: str | Path | None = None) -> list[MCPServerConfig]:
    """Load + validate the MCP server configuration file.

    Returns an empty list when no config file exists (MCP simply inactive).
    """
    resolved = Path(path or os.environ.get("HUGINN_MCP_CONFIG", DEFAULT_CONFIG_PATH))
    if not resolved.exists():
        return []
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MCPConfigError(f"invalid JSON in {resolved}: {exc}") from exc
    configs = validate_config_data(data)
    logger.info(
        "Loaded MCP config from %s (%d server(s), %d enabled)",
        resolved, len(configs), sum(1 for c in configs if c.enabled),
    )
    return configs


_ = Optional
