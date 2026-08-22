"""Tests for ToolRegistry."""

import pytest

from app.models.base import ToolSchema
from app.tools.base import BaseTool, ToolResult
from app.tools.registry import DuplicateToolError, ToolNotFoundError, ToolRegistry


# ---------------------------------------------------------------------------
# Minimal stub tool for testing the registry in isolation
# ---------------------------------------------------------------------------


class _StubTool(BaseTool):
    def __init__(self, tool_name: str) -> None:
        self._name = tool_name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Stub tool: {self._name}"

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self._name,
            description=self.description,
            parameters={"type": "object", "properties": {}, "required": []},
        )

    async def execute(self, arguments):
        return ToolResult.ok(output="stub")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_register_and_get_tool() -> None:
    registry = ToolRegistry()
    tool = _StubTool("alpha")
    registry.register(tool)
    assert registry.get("alpha") is tool


def test_list_returns_all_registered_tools() -> None:
    registry = ToolRegistry()
    registry.register(_StubTool("a"))
    registry.register(_StubTool("b"))
    registry.register(_StubTool("c"))
    names = [t.name for t in registry.list()]
    assert names == ["a", "b", "c"]


def test_schemas_returns_tool_schemas() -> None:
    registry = ToolRegistry()
    registry.register(_StubTool("x"))
    schemas = registry.schemas()
    assert len(schemas) == 1
    assert schemas[0].name == "x"
    assert isinstance(schemas[0], ToolSchema)


def test_unknown_tool_raises_tool_not_found_error() -> None:
    registry = ToolRegistry()
    with pytest.raises(ToolNotFoundError):
        registry.get("nonexistent")


def test_duplicate_registration_raises_error() -> None:
    registry = ToolRegistry()
    registry.register(_StubTool("dup"))
    with pytest.raises(DuplicateToolError):
        registry.register(_StubTool("dup"))


def test_len_reflects_registered_count() -> None:
    registry = ToolRegistry()
    assert len(registry) == 0
    registry.register(_StubTool("one"))
    assert len(registry) == 1


def test_contains_operator() -> None:
    registry = ToolRegistry()
    registry.register(_StubTool("present"))
    assert "present" in registry
    assert "absent" not in registry


def test_schemas_usable_for_model_prompting() -> None:
    """Each schema must have name, description, and a parameters dict."""
    registry = ToolRegistry()
    registry.register(_StubTool("t1"))
    registry.register(_StubTool("t2"))
    for schema in registry.schemas():
        assert schema.name
        assert schema.description
        assert isinstance(schema.parameters, dict)
