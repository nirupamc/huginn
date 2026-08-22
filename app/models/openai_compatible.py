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

logger = logging.getLogger(__name__)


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
        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        return payload

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ModelResponse:
        """Extract the assistant message from a chat completion response."""
        try:
            choice = data["choices"][0]
            content: str = choice.get("message", {}).get("content") or ""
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
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"Unexpected model response structure: {exc}  raw={data}"
            ) from exc
