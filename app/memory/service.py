"""Memory integration service (M3).

Thin wrapper around a memory repository.  Default constructor uses an
in-memory repository (fast tests); pass a ``SqliteMemoryRepository`` for
durable deployments.  The engine depends on this service, not on a concrete
repository.
"""

from __future__ import annotations

from typing import Optional

from app.memory.models import MemoryRetrievalRecord, MemoryWriteRecord


class MemoryService:
    """Persist and retrieve memory integration state for a Run."""

    def __init__(self, repository: Optional["object"] = None) -> None:
        if repository is None:
            from app.persistence.repositories.memory import InMemoryMemoryRepository

            repository = InMemoryMemoryRepository()
        self._repo = repository

    def save_retrieval(self, record: MemoryRetrievalRecord) -> MemoryRetrievalRecord:
        return self._repo.save_retrieval(record)

    def get_retrieval(self, run_id: str) -> Optional[MemoryRetrievalRecord]:
        return self._repo.get_retrieval(run_id)

    def save_write(self, record: MemoryWriteRecord) -> MemoryWriteRecord:
        return self._repo.save_write(record)

    def list_writes(self, run_id: str) -> list[MemoryWriteRecord]:
        return self._repo.list_writes(run_id)

    def clear(self) -> None:
        if hasattr(self._repo, "clear"):
            self._repo.clear()


# Module-level singleton (in-memory default — preserved for backward compat).
memory_service = MemoryService()
