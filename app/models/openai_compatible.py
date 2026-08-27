"""OpenAI-compatible model provider.

Works with any server that exposes the ``/chat/completions`` endpoint in
OpenAI's format — including llama.cpp, Ollama (OpenAI-compat mode), vLLM,
LM Studio, etc.

Configuration is pulled from ``app.config.settings``; all fields can be
overridden via environment variables (see ``.env.example``).
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import settings
from app.models.base import Message, ModelResponse, ToolSchema, Usage

logger = logging.getLogger("huginn.models")


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------


class ProviderError(Exception):
    """Raised when the model provider returns an error or is unreachable."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Provider implementation
# ---------------------------------------------------------------------------


class OpenAICompatibleProvider:
    """Chat completion provider for any OpenAI-compatible HTTP endpoint.

    Args:
        base_url:        Root URL of the API (e.g. ``http://localhost:8080/v1``).
        api_key:         Bearer token; omitted from the request if empty.
        model_name:      Model identifier forwarded to the server.
        timeout_seconds: HTTP request timeout.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        self._base_url = (base_url or settings.model_base_url).rstrip("/")
        self._api_key = api_key if api_key is not None else settings.model_api_key
        self._model_name = model_name or settings.model_name
        self._timeout = timeout_seconds if timeout_seconds is not None else settings.model_timeout_seconds

    # ---------------------------------------------------------------- public

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
    ) -> ModelResponse:
        """Send a chat completion request and return a normalised response.

        Args:
            messages: Ordered conversation history.
            tools:    Optional list of tool schemas to advertise to the model.

        Returns:
            Parsed ``ModelResponse``.

        Raises:
            ProviderError: On any non-2xx HTTP response or network failure.
        """
        payload = self._build_payload(messages, tools or [])
        url = f"{self._base_url}/chat/completions"
        headers = self._build_headers()

        logger.debug("POST %s  model=%s  messages=%d", url, self._model_name, len(messages))

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                raise ProviderError(
                    f"Request to model provider timed out after {self._timeout}s"
                ) from exc
            except httpx.RequestError as exc:
                raise ProviderError(
                    f"Network error contacting model provider: {exc}"
                ) from exc

        if response.status_code >= 400:
            raise ProviderError(
                f"Model provider returned HTTP {response.status_code}: {response.text}",
                status_code=response.status_code,
            )

        return self._parse_response(response.json())

    # --------------------------------------------------------------- private

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _build_payload(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
    ) -> dict[str, Any]:
        """Build the chat completion request payload.

        Huginn uses its own JSON action contract — the model is instructed via
        the system prompt to respond with a bare JSON object of the form
        ``{"type": "tool", ...}`` or ``{"type": "finish", ...}``.

        We intentionally do NOT send the OpenAI ``tools`` / function-calling
        field.  Sending that field causes many local servers (llama.cpp,
        Ollama, LM Studio, vLLM) to switch into native function-calling mode
        and emit ``tool_calls`` with an empty/null ``content`` field instead
        of plain JSON text.  That breaks Huginn's model-agnostic action
        parsing.  Tool schemas are conveyed entirely through the system prompt.
        """
        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        return payload

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ModelResponse:
        """Extract the assistant message from a chat completion response.

        Raises ``ProviderError`` for:
        - missing or empty ``choices``
        - ``message.content`` that is ``None`` or empty string
        - native ``tool_calls`` responses (Huginn does not use vendor
          function-calling; receiving one means the server was sent a
          ``tools`` field it should never have received)
        - any unexpected response structure
        """
        try:
            choice = data["choices"][0]
            message = choice.get("message", {})

            # Detect native tool_calls: some servers emit these when sent a
            # ``tools`` field.  Huginn never sends that field (see
            # _build_payload), so this should not occur in normal operation.
            # Raise a clear error if it does rather than silently returning "".
            if message.get("tool_calls"):
                raise ProviderError(
                    "Provider returned a native 'tool_calls' response instead of plain "
                    "text content.  Huginn requires the model to respond with a bare "
                    "JSON action object in message.content.  "
                    "Check that the server is not in function-calling mode.  "
                    f"raw={data}"
                )

            content: str | None = message.get("content")

            # Explicit check: null or empty content is not usable.
            if not content:
                raise ProviderError(
                    f"Provider returned empty or null message.content.  "
                    f"finish_reason={choice.get('finish_reason')!r}  "
                    f"raw={data}"
                )

            model_name: str = data.get("model", "")
            raw_usage = data.get("usage")
            usage: Usage | None = None
            if raw_usage:
                usage = Usage(
                    prompt_tokens=raw_usage.get("prompt_tokens", 0),
                    completion_tokens=raw_usage.get("completion_tokens", 0),
                    total_tokens=raw_usage.get("total_tokens", 0),
                )
            return ModelResponse(content=content, model=model_name, usage=usage, raw=data)
        except ProviderError:
            raise
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"Unexpected model response structure: {exc}  raw={data}"
            ) from exc
