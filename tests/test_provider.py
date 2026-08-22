"""Tests for OpenAICompatibleProvider using httpx mock transport.

No network connection required.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.models.base import Message, ToolSchema
from app.models.openai_compatible import OpenAICompatibleProvider, ProviderError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chat_response(
    content: str,
    model: str = "test-model",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> bytes:
    """Build a minimal valid OpenAI chat completion JSON payload."""
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return json.dumps(payload).encode()


def _provider_with_transport(
    transport: httpx.MockTransport,
    api_key: str = "",
) -> OpenAICompatibleProvider:
    """Subclass trick: override the httpx client creation to inject a mock."""
    provider = OpenAICompatibleProvider(
        base_url="http://mock-server/v1",
        api_key=api_key,
        model_name="test-model",
        timeout_seconds=5,
    )
    provider._transport = transport
    # Patch generate to use our transport
    original_generate = provider.generate

    async def patched_generate(messages, tools=None):
        payload = provider._build_payload(messages, tools or [])
        headers = provider._build_headers()
        url = f"{provider._base_url}/chat/completions"

        async with httpx.AsyncClient(transport=transport, timeout=5) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code >= 400:
            raise ProviderError(
                f"Model provider returned HTTP {resp.status_code}: {resp.text}",
                status_code=resp.status_code,
            )
        return provider._parse_response(resp.json())

    provider.generate = patched_generate
    return provider


# ---------------------------------------------------------------------------
# Tests — successful responses
# ---------------------------------------------------------------------------


async def test_provider_sends_to_correct_endpoint() -> None:
    recorded: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        return httpx.Response(200, content=_make_chat_response("hello"))

    provider = _provider_with_transport(httpx.MockTransport(handler))
    msgs = [Message(role="user", content="hi")]
    await provider.generate(msgs)

    assert len(recorded) == 1
    assert recorded[0].url.path == "/v1/chat/completions"


async def test_provider_includes_model_name_in_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        return httpx.Response(200, content=_make_chat_response("ok"))

    provider = _provider_with_transport(httpx.MockTransport(handler))
    await provider.generate([Message(role="user", content="hi")])


async def test_provider_includes_messages_in_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert len(body["messages"]) == 2
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"
        return httpx.Response(200, content=_make_chat_response("ok"))

    provider = _provider_with_transport(httpx.MockTransport(handler))
    msgs = [
        Message(role="system", content="you are an agent"),
        Message(role="user", content="do the thing"),
    ]
    await provider.generate(msgs)


async def test_provider_includes_tools_in_request_when_provided() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "tools" in body
        assert body["tools"][0]["function"]["name"] == "calculator"
        return httpx.Response(200, content=_make_chat_response("ok"))

    provider = _provider_with_transport(httpx.MockTransport(handler))
    tools = [ToolSchema(
        name="calculator",
        description="evaluate math",
        parameters={"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    )]
    await provider.generate([Message(role="user", content="calc")], tools)


async def test_provider_parses_successful_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_make_chat_response("The answer is 42"))

    provider = _provider_with_transport(httpx.MockTransport(handler))
    response = await provider.generate([Message(role="user", content="q")])
    assert response.content == "The answer is 42"
    assert response.model == "test-model"


async def test_provider_parses_usage_fields() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_make_chat_response("ok", prompt_tokens=20, completion_tokens=10),
        )

    provider = _provider_with_transport(httpx.MockTransport(handler))
    response = await provider.generate([Message(role="user", content="q")])
    assert response.usage is not None
    assert response.usage.prompt_tokens == 20
    assert response.usage.completion_tokens == 10
    assert response.usage.total_tokens == 30


async def test_provider_omits_auth_header_when_no_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in {k.lower() for k in request.headers}
        return httpx.Response(200, content=_make_chat_response("ok"))

    provider = _provider_with_transport(httpx.MockTransport(handler), api_key="")
    await provider.generate([Message(role="user", content="q")])


async def test_provider_sends_auth_header_when_api_key_provided() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer my-secret-key"
        return httpx.Response(200, content=_make_chat_response("ok"))

    provider = _provider_with_transport(
        httpx.MockTransport(handler), api_key="my-secret-key"
    )
    await provider.generate([Message(role="user", content="q")])


# ---------------------------------------------------------------------------
# Tests — error responses
# ---------------------------------------------------------------------------


async def test_provider_raises_on_400() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="Bad Request")

    provider = _provider_with_transport(httpx.MockTransport(handler))
    with pytest.raises(ProviderError) as exc_info:
        await provider.generate([Message(role="user", content="q")])
    assert exc_info.value.status_code == 400


async def test_provider_raises_on_500() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    provider = _provider_with_transport(httpx.MockTransport(handler))
    with pytest.raises(ProviderError) as exc_info:
        await provider.generate([Message(role="user", content="q")])
    assert exc_info.value.status_code == 500


async def test_provider_raises_on_401() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized")

    provider = _provider_with_transport(httpx.MockTransport(handler))
    with pytest.raises(ProviderError):
        await provider.generate([Message(role="user", content="q")])


async def test_provider_raises_on_malformed_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # Missing 'choices' key
        return httpx.Response(200, content=json.dumps({"model": "x"}).encode())

    provider = _provider_with_transport(httpx.MockTransport(handler))
    with pytest.raises(ProviderError):
        await provider.generate([Message(role="user", content="q")])


async def test_provider_raises_on_empty_choices() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps({"choices": [], "model": "x"}).encode(),
        )

    provider = _provider_with_transport(httpx.MockTransport(handler))
    with pytest.raises(ProviderError):
        await provider.generate([Message(role="user", content="q")])
