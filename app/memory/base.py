"""Memory provider abstraction (M3)."""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from app.memory.models import (
    MemoryEvent,
    MemoryRetrievalResult,
    MemoryWriteResult,
)


@runtime_checkable
class MemoryProvider(Protocol):
    """Provider-neutral memory backend used by the agent engine.

    Two operations:
        * ``retrieve``  — read relevant long-term memory for a query (read-only)
        * ``record_event`` — emit a completion/finding event to the memory layer

    Implementations must NEVER raise for ordinary unavailability (network
    errors, timeouts, non-2xx responses): they return a result with
    ``success=False`` so the engine can degrade gracefully instead of failing
    the run.
    """

    async def retrieve(
        self,
        *,
        query: str,
        namespace: str,
        limit: int,
    ) -> MemoryRetrievalResult:
        ...

    async def record_event(self, event: MemoryEvent) -> MemoryWriteResult:
        ...


def provider_kind(provider: object) -> str:
    """Best-effort provider name for persistence/observability."""
    name = getattr(provider, "kind", None) or getattr(provider, "name", None)
    return str(name) if name is not None else type(provider).__name__
