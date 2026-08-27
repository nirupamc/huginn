"""Deterministic scripted provider/memory fakes for benchmark executions.

These are evaluation-orchestration infrastructure ONLY.  They replace the
model boundary (never the runtime logic): the AgentEngine, ToolExecutor,
approval gates, telemetry and persistence all behave exactly as in
production.  Scripted cases make runtime guarantees benchmarkable without a
live model.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from app.memory.models import MemoryEvent, MemoryItem, MemoryRetrievalResult, MemoryWriteResult
from app.models.base import Message, ModelResponse, ToolSchema
from app.models.openai_compatible import ProviderError


def _action_content(spec: dict[str, Any]) -> str:
    """Serialise a scripted action dict exactly like the model contract."""
    if spec.get("type") == "tool":
        return json.dumps(
            {
                "type": "tool",
                "tool": spec["tool"],
                "arguments": spec.get("arguments") or {},
            },
            separators=(",", ":"),
        )
    return json.dumps(
        {"type": "finish", "result": spec.get("result", "")},
        separators=(",", ":"),
    )


class ScriptedModelProvider:
    """Returns queued scripted responses in order (deterministic).

    Each spec is one of:

    * ``{"type": "tool",   "tool": ..., "arguments": {...}}``
    * ``{"type": "finish", "result": ...}``
    * ``{"error": "message"}`` — raises ``ProviderError`` (model failure case)

    Reports no token usage — token metrics stay explicitly unknown for
    scripted executions (M5 semantics).
    """

    def __init__(self, specs: list[dict[str, Any]]) -> None:
        self._queue: deque[dict[str, Any]] = deque(specs)
        self.model_name = "scripted-model"
        self.calls = 0

    async def generate(
        self, messages: list[Message], tools: list[ToolSchema] | None = None
    ) -> ModelResponse:
        self.calls += 1
        if not self._queue:
            raise ProviderError(
                "ScriptedModelProvider queue exhausted — add more script entries"
            )
        spec = self._queue.popleft()
        if "error" in spec:
            raise ProviderError(str(spec["error"]))
        return ModelResponse(
            content=_action_content(spec), model=self.model_name, usage=None
        )


class ScriptedMemoryProvider:
    """Deterministic in-process memory provider returning fixed items.

    Used only when a benchmark case explicitly tests memory behaviour; the
    default evaluation memory provider is Null (no live Munin pollution).
    """

    kind = "mock"

    def __init__(self, items: list[str]) -> None:
        self._items = [MemoryItem(content=c, source="benchmark") for c in items]
        self.retrieve_calls: list[dict[str, Any]] = []
        self.record_calls: list[MemoryEvent] = []

    async def retrieve(self, *, query: str, namespace: str, limit: int) -> MemoryRetrievalResult:
        self.retrieve_calls.append({"query": query, "namespace": namespace, "limit": limit})
        return MemoryRetrievalResult(
            query=query,
            namespace=namespace,
            provider="mock",
            success=True,
            items=self._items[:limit],
        )

    async def record_event(self, event: MemoryEvent) -> MemoryWriteResult:
        self.record_calls.append(event)
        return MemoryWriteResult(provider="mock", success=True, event_id="bench-write")
