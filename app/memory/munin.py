"""Munin memory adapter (M3).

Talks to Munin exclusively over HTTP (never imports Munin modules):

* retrieval  — ``POST /api/v1/context``  (read-only context assembly)
* event write — ``POST /api/v1/events``  (Munin's admission pipeline decides
  store / drop / deduplicate; Huginn only emits).

All network / non-2xx failures are normalised into ``success=False`` results so
an unavailable Munin never fails an agent run.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from app.memory.models import (
    MemoryEvent,
    MemoryItem,
    MemoryRetrievalResult,
    MemoryWriteResult,
)

logger = logging.getLogger("huginn.memory")

kind = "munin"


class MuninMemoryProvider:
    """Durable long-term memory provider backed by a Munin HTTP API.

    Args:
        base_url:           Munin root URL (e.g. ``http://localhost:8001``).
        namespace:          Memory namespace.
        api_key:            Optional bearer token.
        timeout_seconds:    Per-request timeout.
        default_limit:      Default number of memory items to retrieve.
    """

    kind: str = "munin"

    def __init__(
        self,
        base_url: str,
        namespace: str,
        api_key: str = "",
        timeout_seconds: int = 10,
        default_limit: int = 5,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._namespace = namespace
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._default_limit = default_limit

    # --------------------------------------------------------------- helpers

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout)

    # ------------------------------------------------------------ retrieve

    async def retrieve(
        self,
        *,
        query: str,
        namespace: str,
        limit: int,
    ) -> MemoryRetrievalResult:
        """Retrieve relevant memories for *query* via Munin context assembly."""
        started = datetime.now(timezone.utc)
        payload: dict[str, Any] = {
            "query": query,
            "namespace": namespace or self._namespace,
            "max_memories": max(1, int(limit or self._default_limit)),
        }
        try:
            async with self._client() as client:
                resp = await client.post("/api/v1/context", json=payload, headers=self._headers())
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            return MemoryRetrievalResult(
                query=query, namespace=namespace, provider="munin",
                success=False, items=[], retrieved_at=started,
                error=f"Munin retrieval transport error: {exc}",
                latency_ms=_elapsed_ms(started),
            )

        if resp.status_code != 200:
            return MemoryRetrievalResult(
                query=query, namespace=namespace, provider="munin",
                success=False, items=[], retrieved_at=started,
                error=f"Munin context endpoint returned HTTP {resp.status_code}",
                latency_ms=_elapsed_ms(started),
            )

        try:
            data = resp.json()
        except ValueError as exc:
            return MemoryRetrievalResult(
                query=query, namespace=namespace, provider="munin",
                success=False, items=[], retrieved_at=started,
                error=f"Munin returned malformed JSON: {exc}",
                latency_ms=_elapsed_ms(started),
            )

        items: list[MemoryItem] = []
        for m in data.get("memories_used", []) or []:
            items.append(MemoryItem(
                id=m.get("memory_id"),
                content=m.get("content", ""),
                score=m.get("final_score", m.get("semantic_score")),
                memory_type=m.get("memory_type"),
                source="munin",
            ))

        return MemoryRetrievalResult(
            query=query,
            namespace=namespace,
            provider="munin",
            success=True,
            items=items,
            context_text=data.get("context"),
            retrieved_at=started,
            latency_ms=_elapsed_ms(started),
        )

    # ----------------------------------------------------------- events

    async def record_event(self, event: MemoryEvent) -> MemoryWriteResult:
        """Emit a completion event to Munin.

        Munin owns admission/scoring/deduplication — Huginn only hands it the
        event and records whether Munin accepted it.
        """
        started = datetime.now(timezone.utc)
        payload: dict[str, Any] = {
            "namespace": self._namespace,
            "role": event.role,
            "content": event.content,
            "metadata": event.metadata,
        }
        try:
            async with self._client() as client:
                resp = await client.post("/api/v1/events", json=payload, headers=self._headers())
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            return MemoryWriteResult(
                provider="munin", success=False, written_at=started,
                error=f"Munin write transport error: {exc}", latency_ms=_elapsed_ms(started),
            )

        if resp.status_code >= 400:
            return MemoryWriteResult(
                provider="munin", success=False, written_at=started,
                error=f"Munin events endpoint returned HTTP {resp.status_code}",
                latency_ms=_elapsed_ms(started),
            )

        try:
            body = resp.json()
        except ValueError:
            body = {}

        return MemoryWriteResult(
            provider="munin",
            success=True,
            event_id=body.get("id"),
            written_at=started,
            latency_ms=_elapsed_ms(started),
        )


def _elapsed_ms(started: datetime) -> Optional[float]:
    return (datetime.now(timezone.utc) - started).total_seconds() * 1000.0
