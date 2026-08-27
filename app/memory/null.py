"""Null / disabled memory provider (M3).

When ``HUGINN_MEMORY_PROVIDER=none`` (the default) Huginn uses this provider.
Retrieval returns an empty success result; event writes are no-ops reported as
skipped.  Huginn therefore behaves exactly like M2 and starts/stops with no
external memory dependency.

This provider is intentionally network-free: it is safe in unit tests and in
environments without Munin.
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.memory.base import provider_kind
from app.memory.models import MemoryRetrievalResult, MemoryWriteResult

kind = "none"


class NullMemoryProvider:
    """No-op memory provider — the safe default when memory is disabled."""

    kind: str = "none"

    async def retrieve(
        self,
        *,
        query: str,
        namespace: str,
        limit: int,
    ) -> MemoryRetrievalResult:
        return MemoryRetrievalResult(
            query=query,
            namespace=namespace,
            provider="none",
            success=True,
            items=[],
            retrieved_at=datetime.now(timezone.utc),
        )

    async def record_event(self, event) -> MemoryWriteResult:
        return MemoryWriteResult(
            provider="none",
            success=True,
            event_id=None,
            written_at=datetime.now(timezone.utc),
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging convenience
        return "NullMemoryProvider()"


_ = provider_kind
