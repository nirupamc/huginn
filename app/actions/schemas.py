"""Structured action contract for the Huginn agent loop.

The model is permitted to return exactly one of two action types:

* TOOL   — invoke a named tool with a JSON argument object
* FINISH — end the run with a final answer string

Using a Pydantic discriminated union ensures that malformed or unknown
action types are rejected at the boundary before they reach the runtime.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# TOOL action
# ---------------------------------------------------------------------------


class ToolAction(BaseModel):
    """Instructs the runtime to invoke a registered tool.

    Example payload::

        {
            "type": "tool",
            "tool": "read_file",
            "arguments": {"path": "alpha.txt"}
        }
    """

    type: Literal["tool"] = "tool"
    tool: str = Field(..., description="Name of the tool to invoke")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Key-value arguments passed to the tool",
    )

    @field_validator("tool")
    @classmethod
    def tool_name_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("tool name must be a non-empty string")
        return v


# ---------------------------------------------------------------------------
# FINISH action
# ---------------------------------------------------------------------------


class FinishAction(BaseModel):
    """Signals that the agent has completed its goal.

    Example payload::

        {
            "type": "finish",
            "result": "The answer is 42."
        }
    """

    type: Literal["finish"] = "finish"
    result: str = Field(..., description="Final answer or summary for the user")

    @field_validator("result")
    @classmethod
    def result_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("finish result must be a non-empty string")
        return v


# ---------------------------------------------------------------------------
# Discriminated union
# ---------------------------------------------------------------------------

# The `type` field is the discriminator; Pydantic will route to the correct
# model before attempting full validation.
Action = Annotated[
    Union[ToolAction, FinishAction],
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Parsing helper
# ---------------------------------------------------------------------------


class ActionParseError(ValueError):
    """Raised when a raw dict cannot be parsed into a valid Action."""


def parse_action(raw: dict[str, Any]) -> Union[ToolAction, FinishAction]:
    """Parse a raw dictionary into a typed Action.

    Raises ``ActionParseError`` on any validation failure so callers do not
    have to handle raw Pydantic exceptions.

    Args:
        raw: Dictionary typically decoded from the model's JSON output.

    Returns:
        A validated ``ToolAction`` or ``FinishAction`` instance.
    """
    from pydantic import TypeAdapter, ValidationError

    adapter: TypeAdapter[Action] = TypeAdapter(Action)  # type: ignore[type-arg]
    try:
        return adapter.validate_python(raw)
    except ValidationError as exc:
        raise ActionParseError(f"Invalid action payload: {exc}") from exc
    except Exception as exc:
        raise ActionParseError(f"Unexpected error parsing action: {exc}") from exc
