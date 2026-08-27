"""Huginn memory abstraction package (M3).

Public surface:
    MemoryProvider        — provider-neutral protocol
    NullMemoryProvider     — disabled/no-op default
    MuninMemoryProvider    — Munin HTTP adapter
    MemoryService          — local persistence of integration state
    build_memory_provider  — factory from settings
"""

from __future__ import annotations

from app.memory.models import (
    MemoryEvent,
    MemoryItem,
    MemoryRetrievalResult,
    MemoryWriteResult,
)
