"""M7 unit tests — config validation, namespacing, adapter behaviour."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.mcp.config import MCPConfigError, load_mcp_config, validate_config_data
from app.mcp.errors import (
    MCPConnectionError,
    MCPTimeoutError,
    MCPToolNotFoundError,
)
from app.mcp.models import MCPServerConfig, MCPToolDefinition, sanitize_name_fragment
from app.tools.base import ToolResult, ToolRisks
from app.tools.errors import ToolErrorCode


# ---------------------------------------------------------------------------
# Config validation (§54)
# ---------------------------------------------------------------------------


def _cfg(tmp_path: Path, data) -> Path:
    p = tmp_path / "mcp.json"
    if isinstance(data, str):
        p.write_text(data, encoding="utf-8")
    else:
        p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_valid_config_loads() -> None:
    configs = validate_config_data({
        "version": 1,
        "servers": [
            {"name": "a", "transport": "stdio", "command": "python", "args": ["s.py"]},
            {"name": "b", "transport": "streamable_http", "url": "http://localhost:9000/mcp"},
        ],
    })
    assert [c.name for c in configs] == ["a", "b"]
    assert configs[0].enabled is True           # default
    assert configs[0].required is False         # default (§30)
    assert configs[1].timeout_seconds == 30.0   # default


def test_invalid_config_duplicate_names_rejected(tmp_path: Path) -> None:
    with pytest.raises(MCPConfigError, match="duplicate server name"):
        validate_config_data({
            "servers": [
                {"name": "x", "transport": "stdio", "command": "python"},
                {"name": "x", "transport": "streamable_http", "url": "http://x/mcp"},
            ],
        })


def test_invalid_config_unsupported_transport_rejected(tmp_path: Path) -> None:
    with pytest.raises(MCPConfigError, match="unsupported transport"):
        validate_config_data({
            "servers": [{"name": "x", "transport": "carrier_pigeon"}],
        })


def test_invalid_config_stdio_requires_command(tmp_path: Path) -> None:
    with pytest.raises(MCPConfigError, match="requires 'command'"):
        validate_config_data({
            "servers": [{"name": "x", "transport": "stdio"}],
        })


def test_invalid_config_http_requires_url(tmp_path: Path) -> None:
    with pytest.raises(MCPConfigError, match="requires 'url'"):
        validate_config_data({
            "servers": [{"name": "x", "transport": "streamable_http"}],
        })


def test_invalid_config_bad_url_rejected(tmp_path: Path) -> None:
    with pytest.raises(MCPConfigError, match="http"):
        validate_config_data({
            "servers": [{"name": "x", "transport": "streamable_http",
                         "url": "ftp://nope"}],
        })


def test_invalid_config_duplicate_tool_policies_rejected() -> None:
    with pytest.raises(MCPConfigError, match="duplicate tool_policies"):
        validate_config_data({
            "servers": [{
                "name": "x", "transport": "stdio", "command": "python",
                "tool_policies": [
                    {"tool": "t"},
                    {"tool": "t", "risk_level": "high"},
                ],
            }],
        })


def test_config_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_mcp_config(tmp_path / "nothing.json") == []


def test_config_env_substitution(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MY_SECRET_TOKEN", "tok-123")
    path = _cfg(tmp_path, {
        "servers": [{
            "name": "remote", "transport": "streamable_http",
            "url": "http://localhost:9000/mcp",
            "headers": {"Authorization": "Bearer ${MY_SECRET_TOKEN}"},
        }],
    })
    configs = load_mcp_config(path)
    assert configs[0].headers["Authorization"] == "Bearer tok-123"


def test_config_unset_env_resolves_empty_not_error(tmp_path: Path) -> None:
    path = _cfg(tmp_path, {
        "servers": [{
            "name": "remote", "transport": "streamable_http",
            "url": "http://localhost:9000/mcp",
            "headers": {"Authorization": "Bearer ${DEFINITELY_UNSET_VAR_XYZ}"},
        }],
    })
    configs = load_mcp_config(path)
    assert configs[0].headers["Authorization"] == "Bearer "


def test_invalid_json_fails_clearly(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(MCPConfigError, match="invalid JSON"):
        load_mcp_config(p)


# ---------------------------------------------------------------------------
# Namespacing (§15/§16)
# ---------------------------------------------------------------------------


def test_registry_names_are_deterministic_and_namespaced() -> None:
    cfg = MCPServerConfig(name="project-tools", transport="stdio", command="python")
    assert cfg.registry_tool_name("search_files") == "mcp.project-tools.search_files"
    # Same input → same output; different tool → different name.
    assert cfg.registry_tool_name("search_files") == cfg.registry_tool_name("search_files")
    assert cfg.registry_tool_name("other") != cfg.registry_tool_name("search_files")


def test_sanitisation_of_hostile_names() -> None:
    assert sanitize_name_fragment("weird name!") == "weird_name_"
    assert sanitize_name_fragment("") == "unnamed"
    cfg = MCPServerConfig(name="a b/c", transport="stdio", command="python")
    assert cfg.namespace == "a_b_c"


def test_namespaced_name_preserves_remote_identity() -> None:
    """Registry name vs remote name are distinct (§16)."""
    cfg = MCPServerConfig(name="github", transport="stdio", command="python")
    definition = MCPToolDefinition(
        server_name="github",
        remote_name="create_issue",
        registry_name=cfg.registry_tool_name("create_issue"),
        description="Create an issue",
        input_schema={"type": "object"},
    )
    assert definition.remote_name == "create_issue"
    assert definition.registry_name == "mcp.github.create_issue"


def test_namespace_collision_between_servers_rejected() -> None:
    # Both names sanitise to namespace "a_b".
    with pytest.raises(MCPConfigError, match="both sanitise"):
        validate_config_data({
            "servers": [
                {"name": "a.b", "transport": "stdio", "command": "python"},
                {"name": "a b", "transport": "stdio", "command": "python"},
            ],
        })


# ---------------------------------------------------------------------------
# Adapter approval metadata + schema validation strategy (§23–25)
# ---------------------------------------------------------------------------


class _FakeManager:
    def __init__(self, result=None, exc=None):
        self._result = result
        self._exc = exc

    async def call_by_registry_name(self, name, arguments):
        if self._exc is not None:
            raise self._exc
        return self._result, None


def _definition(schema=None, annotations=None):
    return MCPToolDefinition(
        server_name="test",
        remote_name="echo",
        registry_name="mcp.test.echo",
        description="Echo a message",
        input_schema=schema or {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        },
        annotations=annotations or {},
    )


def _adapter(manager, definition, policy_overrides=None):
    from app.mcp.adapter import MCPToolAdapter

    config = MCPServerConfig(
        name="test", transport="stdio", command="python",
        tool_policies=policy_overrides or [],
    )
    return MCPToolAdapter(_FakeManager(), definition, config)


def test_unknown_mcp_tool_defaults_to_ask() -> None:
    adapter = _adapter(None, _definition())
    assert adapter.requires_approval is True      # conservative (§23)
    assert adapter.risk_level is ToolRisks.MEDIUM
    assert adapter.read_only is False             # never trusts hints alone


def test_local_policy_is_authoritative_over_annotations() -> None:
    # Remote claims read-only; local policy says requires_approval → ASK wins.
    definition = _definition(annotations={"read_only_hint": True})
    policies = [{"tool": "echo", "requires_approval": True, "read_only": False}]
    adapter = _adapter(None, definition, policies)
    assert adapter.requires_approval is True
    assert adapter.read_only is False


def test_policy_can_mark_tool_safe_without_trusting_description() -> None:
    policies = [{"tool": "echo", "risk_level": "low", "requires_approval": False}]
    adapter = _adapter(None, _definition(), policies)
    assert adapter.requires_approval is False
    assert adapter.risk_level is ToolRisks.LOW


def test_schema_property_exposes_full_json_schema() -> None:
    schema = {
        "type": "object",
        "properties": {
            "filter": {
                "type": "object",
                "properties": {"kind": {"enum": ["a", "b"]}},
            },
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["filter"],
        "additionalProperties": False,
    }
    adapter = _adapter(None, _definition(schema))
    tool_schema = adapter.schema
    assert tool_schema.name == "mcp.test.echo"
    assert tool_schema.parameters["additionalProperties"] is False
    assert "enum" in tool_schema.parameters["properties"]["filter"]["properties"]["kind"]


async def test_invalid_arguments_never_reach_remote() -> None:
    calls: list[tuple] = []

    class CountingManager:
        async def call_by_registry_name(self, name, arguments):
            calls.append((name, arguments))
            raise AssertionError("remote should not be called")

    from app.mcp.adapter import MCPToolAdapter

    adapter = MCPToolAdapter(
        CountingManager(),
        _definition(),
        MCPServerConfig(name="test", transport="stdio", command="python"),
    )
    result = await adapter.execute({"wrong_field": 1})     # missing required
    assert result.success is False
    assert result.metadata["error_code"] is ToolErrorCode.INVALID_ARGUMENTS
    assert calls == []


async def test_nested_schema_validation() -> None:
    from app.mcp.adapter import MCPToolAdapter

    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "options": {
                "type": "object",
                "properties": {
                    "mode": {"enum": ["fast", "deep"]},
                    "limit": {"type": "integer", "minimum": 1},
                },
                "required": ["mode"],
            },
        },
        "required": ["query", "options"],
    }

    class OkManager:
        async def call_by_registry_name(self, name, arguments):
            return type("R", (), {
                "success": True, "is_error": False,
                "text_parts": ["ok"], "structured_content": None,
                "result_kind": "complete", "error_message": None,
            })(), None

    adapter = MCPToolAdapter(
        OkManager(), _definition(schema),
        MCPServerConfig(name="test", transport="stdio", command="python"),
    )
    ok = await adapter.execute({"query": "x", "options": {"mode": "fast"}})
    assert ok.success is True

    bad_enum = await adapter.execute({"query": "x", "options": {"mode": "bogus"}})
    assert bad_enum.metadata["error_code"] is ToolErrorCode.INVALID_ARGUMENTS

    bad_type = await adapter.execute({"query": 5, "options": {"mode": "fast"}})
    assert bad_type.metadata["error_code"] is ToolErrorCode.INVALID_ARGUMENTS


# ---------------------------------------------------------------------------
# Failure mapping (§20)
# ---------------------------------------------------------------------------


async def _execute_with_manager(manager, definition=None):
    from app.mcp.adapter import MCPToolAdapter

    adapter = MCPToolAdapter(
        manager,
        definition or _definition(),
        MCPServerConfig(name="test", transport="stdio", command="python"),
    )
    return await adapter.execute({"message": "hi"})


async def test_connection_failure_maps_to_temporary_retryable() -> None:
    result = await _execute_with_manager(_FakeManager(exc=MCPConnectionError("down")))
    assert result.success is False
    assert result.metadata["error_code"] is ToolErrorCode.TEMPORARY_FAILURE
    assert result.metadata.get("retryable") is True


async def test_timeout_maps_to_timeout_code() -> None:
    result = await _execute_with_manager(_FakeManager(exc=MCPTimeoutError("slow")))
    assert result.metadata["error_code"] is ToolErrorCode.TIMEOUT


async def test_remote_missing_tool_maps_to_not_found() -> None:
    result = await _execute_with_manager(_FakeManager(exc=MCPToolNotFoundError("gone")))
    assert result.metadata["error_code"] is ToolErrorCode.NOT_FOUND


async def test_remote_execution_error_maps_to_execution_error() -> None:
    from app.mcp.models import MCPToolCallResult

    failing = MCPToolCallResult(
        success=False, is_error=True,
        text_parts=["boom happened"], error_message="boom happened",
        result_kind="complete",
    )
    result = await _execute_with_manager(_FakeManager(result=failing))
    assert result.metadata["error_code"] is ToolErrorCode.EXECUTION_ERROR
    assert "boom" in (result.error or "")


async def test_input_required_normalised_as_unsupported() -> None:
    from app.mcp.models import MCPToolCallResult

    mrtr = MCPToolCallResult(
        success=False, is_error=True, result_kind="input_required",
        error_message="input-required flow",
    )
    result = await _execute_with_manager(_FakeManager(result=mrtr))
    assert result.success is False
    assert "input" in (result.error or "").lower()


# ---------------------------------------------------------------------------
# Result normalisation (§19)
# ---------------------------------------------------------------------------


async def test_multi_part_content_joined_deterministically() -> None:
    from app.mcp.models import MCPToolCallResult

    multi = MCPToolCallResult(
        success=True,
        text_parts=["first line", "second line"],
        structured_content={"z": 1, "a": [2, 3]},
        result_kind="complete",
    )
    result = await _execute_with_manager(_FakeManager(result=multi))
    lines = result.output.splitlines()
    assert lines[0] == "first line"
    assert lines[1] == "second line"
    assert lines[2].startswith("[structured] {")
    # Deterministic key order (sort_keys).
    assert '"a"' in lines[2] and '"z"' in lines[2]
    assert lines[2].index('"a"') < lines[2].index('"z"')


async def test_empty_result_normalises_to_placeholder() -> None:
    from app.mcp.models import MCPToolCallResult

    empty = MCPToolCallResult(success=True, text_parts=[], result_kind="complete")
    result = await _execute_with_manager(_FakeManager(result=empty))
    assert result.success is True
    assert result.output == "(empty result)"
