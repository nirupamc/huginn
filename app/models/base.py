"""Model provider protocol and shared message / response types.

These contracts define how the rest of the application talks to any model
backend.  The OpenAI-compatible provider in ``openai_compatible.py`` is the
first concrete implementation.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------


class Message(BaseModel):
    """A single message in the conversation history.

    Roles follow the OpenAI convention: ``system``, ``user``, ``assistant``.
    """

    role: str = Field(..., description="Message role: system | user | assistant")
    content: str = Field(..., description="Text content of the message")


# ---------------------------------------------------------------------------
# Tool schema
# ---------------------------------------------------------------------------


class ToolSchema(BaseModel):
    """Minimal representation of a tool as seen by the model.

    This is what gets serialised into the ``tools`` parameter of a chat
    completion request.  The ``parameters`` dict should follow JSON Schema.
    """

    name: str = Field(..., description="Tool identifier")
    description: str = Field(..., description="Plain-language description for the model")
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema object describing the tool's arguments",
    )


# ---------------------------------------------------------------------------
# Usage / token accounting
# ---------------------------------------------------------------------------


class Usage(BaseModel):
    """Token usage reported by the model provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


# ---------------------------------------------------------------------------
# Model response
# ---------------------------------------------------------------------------


class ModelResponse(BaseModel):
    """Normalised response returned by any ModelProvider.

    The ``content`` field carries the raw text reply from the model.  When
    the agent loop is implemented it will parse ``content`` (or a structured
    tool_call field) into a typed ``Action``.
    """

    content: str = Field(..., description="Raw text content from the model")
    model: str = Field(default="", description="Model identifier echoed by the provider")
    usage: Optional[Usage] = Field(default=None)
    raw: Optional[dict[str, Any]] = Field(
        default=None,
        description="Full provider response for debugging / tracing",
    )


# ---------------------------------------------------------------------------
# Provider protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ModelProvider(Protocol):
    """Abstract interface that every model backend must satisfy.

    Huginn never calls a provider directly by class — it always goes through
    this protocol so that backends remain swappable.
    """

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
    ) -> ModelResponse:
        """Send a chat completion request and return a normalised response.

        Args:
            messages: Ordered conversation history (system + user + assistant).
            tools:    Tool schemas available to the model in this turn.

        Returns:
            A ``ModelResponse`` with the model's reply.
        """
        ...
