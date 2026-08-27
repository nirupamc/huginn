"""Tracer implementations (M2).

``Tracer`` is the protocol the engine depends on — it only needs ``append``
and ``get_by_run``.  Two implementations are provided:

* ``InMemoryTracer`` — append-only in-process store (used by unit tests and
  as the historical default).
* ``SqliteTracer``   — durable store backed by a ``TraceRepository``.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

from app.tracing.models import TraceRecord


@runtime_checkable
class Tracer(Protocol):
    """Minimal tracing contract required by the agent engine."""

    def append(self, record: TraceRecord) -> None: ...

    def get_by_run(self, run_id: str) -> list[TraceRecord]: ...


class InMemoryTracer:
    """Append-only in-memory store for trace records."""

    def __init__(self) -> None:
        # run_id → ordered list of TraceRecord
        from collections import defaultdict

        self._records: dict[str, list[TraceRecord]] = defaultdict(list)

    # ---------------------------------------------------------------- write

    def append(self, record: TraceRecord) -> None:
        """Persist a trace record."""
        self._records[record.run_id].append(record)

    def save(self, record: TraceRecord) -> None:
        """Upsert a trace record by id (M4 — updates pause-time traces)."""
        records = self._records[record.run_id]
        for idx, existing in enumerate(records):
            if existing.id == record.id:
                records[idx] = record
                return
        records.append(record)

    # ----------------------------------------------------------------- read

    def get_by_run(self, run_id: str) -> list[TraceRecord]:
        """Return all trace records for a given run, in append order."""
        return list(self._records.get(run_id, []))

    def count(self, run_id: str | None = None) -> int:
        """Return the total number of stored records."""
        if run_id is not None:
            return len(self._records.get(run_id, []))
        return sum(len(v) for v in self._records.values())

    def clear(self) -> None:
        """Remove all records — useful for test isolation."""
        self._records.clear()


class SqliteTracer:
    """Durable tracer backed by a ``TraceRepository``."""

    def __init__(self, repository: Any) -> None:
        self._repo = repository

    def append(self, record: TraceRecord) -> None:
        self._repo.add(record)

    def save(self, record: TraceRecord) -> None:
        """Upsert a trace record by id (M4 — updates pause-time traces)."""
        if hasattr(self._repo, "save"):
            self._repo.save(record)
        else:  # pragma: no cover - repos without upsert fall back to append
            self._repo.add(record)

    def get_by_run(self, run_id: str) -> list[TraceRecord]:
        return self._repo.list_by_run(run_id)

    def count(self, run_id: str | None = None) -> int:
        if run_id is not None:
            return len(self._repo.list_by_run(run_id))
        raise NotImplementedError("Global trace count is not supported for the SQLite tracer")

    def clear(self) -> None:
        if hasattr(self._repo, "clear"):
            self._repo.clear()
