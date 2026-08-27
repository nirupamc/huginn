"""M3 memory domain models.

These are provider-neutral: they describe the *shape* of memory Huginn
consumes/emits, regardless of whether the backend is Munin or disabled.

The local database stores only the *integration state* (a retrieval snapshot
for resumption, and a write outcome for observability) — never a duplicate of
Munin's own memory database.  ``items`` is stored as JSON; no pickle is used.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


class MemoryItem(BaseModel):
    """A single retrieved memory item (read-only context)."""

    id: Optional[str] = Field(default=None)
    content: str = Field(..., description="The memory text surfaced to the model")
    score: Optional[float] = Field(default=None, description="Relevance/score from the provider")
    memory_type: Optional[str] = Field(default=None, description="Provider memory type, if any")
    source: Optional[str] = Field(default=None, description="Origin provider, e.g. 'munin'")


class MemoryRetrievalResult(BaseModel):
    """Outcome of one memory retrieval call."""

    query: str = Field(..., description="The query used to retrieve memory")
    namespace: str = Field(..., description="Memory namespace")
    provider: str = Field(..., description="Provider that answered, e.g. 'none'/'munin'")
    success: bool = Field(..., description="Whether retrieval itself succeeded")
    items: list[MemoryItem] = Field(default_factory=list, description="Retrieved memory items")
    context_text: Optional[str] = Field(
        default=None,
        description="Pre-assembled context text from the provider, if any",
    )
    retrieved_at: datetime = Field(default_factory=_now)
    error: Optional[str] = Field(default=None, description="Error message when success=False")
    warning: Optional[str] = Field(
        default=None,
        description="Non-fatal warning, e.g. provider unavailable, run continued",
    )
    latency_ms: Optional[float] = Field(default=None, ge=0.0)

    @property
    def item_count(self) -> int:
        return len(self.items)


class MemoryEvent(BaseModel):
    """An event Huginn emits to the memory layer."""

    role: Literal["assistant"] = Field(..., description="Event role; always 'assistant' for Huginn")
    content: str = Field(..., description="Human-readable event content")
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryWriteResult(BaseModel):
    """Outcome of one memory event write call."""

    provider: str = Field(..., description="Provider that was contacted")
    success: bool = Field(..., description="Whether the write succeeded")
    event_id: Optional[str] = Field(default=None, description="Provider event id, if assigned")
    written_at: datetime = Field(default_factory=_now)
    error: Optional[str] = Field(default=None)
    latency_ms: Optional[float] = Field(default=None, ge=0.0)


class MemoryRetrievalRecord(BaseModel):
    """Durable snapshot of a retrieval, persisted for resume determinism."""

    id: str = Field(default_factory=_new_id)
    run_id: str = Field(...)
    query: str = Field(...)
    namespace: str = Field(...)
    provider: str = Field(...)
    success: bool = Field(...)
    item_count: int = Field(...)
    context_text: Optional[str] = None
    items: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_at: datetime = Field(default_factory=_now)
    error: Optional[str] = None
    warning: Optional[str] = None


class MemoryWriteRecord(BaseModel):
    """Durable record of a completion-event write attempt."""

    id: str = Field(default_factory=_new_id)
    run_id: str = Field(...)
    provider: str = Field(...)
    success: bool = Field(...)
    event_id: Optional[str] = None
    event_role: Optional[str] = None
    event_content: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    written_at: datetime = Field(default_factory=_now)
    error: Optional[str] = None
    latency_ms: Optional[float] = None
