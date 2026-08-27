"""In-memory memory-repository (M3).

Default, network-free store for memory integration records.  Domain record
objects are stored by identity, so mutations persist automatically (``save``
is effectively a no-op, mirroring the Task/Run in-memory repositories).
"""

from __future__ import annotations

from typing import Optional

from app.memory.models import MemoryRetrievalRecord, MemoryWriteRecord


def _ok(record):
    return record


class InMemoryMemoryRepository:
    """Read-only-ish in-memory store for memory integration records."""

    def __init__(self) -> None:
        self._retrievals: dict[str, MemoryRetrievalRecord] = {}
        self._writes: dict[str, list[MemoryWriteRecord]] = {}
        # run_id -> ordered list of write records
        from collections import defaultdict

        self._writes = defaultdict(list)

    def save_retrieval(self, record: MemoryRetrievalRecord) -> MemoryRetrievalRecord:
        self._retrievals[record.run_id] = record
        return record

    def get_retrieval(self, run_id: str) -> Optional[MemoryRetrievalRecord]:
        return self._retrievals.get(run_id)

    def save_write(self, record: MemoryWriteRecord) -> MemoryWriteRecord:
        self._writes[record.run_id].append(record)
        return record

    def list_writes(self, run_id: str) -> list[MemoryWriteRecord]:
        return list(self._writes.get(run_id, []))

    def clear(self) -> None:
        self._retrievals.clear()
        self._writes.clear()
