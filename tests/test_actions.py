"""Tests for the structured action contract."""

import pytest

from app.actions.schemas import (
    ActionParseError,
    FinishAction,
    ToolAction,
    parse_action,
)


# ---------------------------------------------------------------------------
# Valid TOOL action
# ---------------------------------------------------------------------------


def test_valid_tool_action_parses() -> None:
    raw = {"type": "tool", "tool": "read_file", "arguments": {"path": "alpha.txt"}}
    action = parse_action(raw)
    assert isinstance(action, ToolAction)
    assert action.tool == "read_file"
    assert action.arguments == {"path": "alpha.txt"}


def test_tool_action_empty_arguments_defaults_to_dict() -> None:
    raw = {"type": "tool", "tool": "list_files"}
    action = parse_action(raw)
    assert isinstance(action, ToolAction)
    assert action.arguments == {}


# ---------------------------------------------------------------------------
# Valid FINISH action
# ---------------------------------------------------------------------------


def test_valid_finish_action_parses() -> None:
    raw = {"type": "finish", "result": "The answer is 42."}
    action = parse_action(raw)
    assert isinstance(action, FinishAction)
    assert action.result == "The answer is 42."


# ---------------------------------------------------------------------------
# Malformed / invalid inputs
# ---------------------------------------------------------------------------


def test_unknown_action_type_rejected() -> None:
    with pytest.raises(ActionParseError):
        parse_action({"type": "plan", "details": "..."})


def test_missing_type_rejected() -> None:
    with pytest.raises(ActionParseError):
        parse_action({"tool": "calculator", "arguments": {}})


def test_tool_action_missing_tool_name_rejected() -> None:
    with pytest.raises(ActionParseError):
        parse_action({"type": "tool", "arguments": {}})


def test_tool_action_empty_tool_name_rejected() -> None:
    with pytest.raises(ActionParseError):
        parse_action({"type": "tool", "tool": "   ", "arguments": {}})


def test_finish_action_missing_result_rejected() -> None:
    with pytest.raises(ActionParseError):
        parse_action({"type": "finish"})


def test_finish_action_empty_result_rejected() -> None:
    with pytest.raises(ActionParseError):
        parse_action({"type": "finish", "result": "   "})


def test_completely_empty_dict_rejected() -> None:
    with pytest.raises(ActionParseError):
        parse_action({})


def test_non_dict_arguments_rejected() -> None:
    """arguments must be a JSON object, not a list or string."""
    with pytest.raises(ActionParseError):
        parse_action({"type": "tool", "tool": "calculator", "arguments": "2+2"})
