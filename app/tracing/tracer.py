"""In-memory tracer for Huginn.

Stores ``TraceRecord`` objects in memory, grouped by run ID.  This will be
replaced by a durable storage backend in a later milestone, but the
interface is designed to be easy to swap out.
"""

from __future__ import annotations

from collections import defaultdict

from app.tracing.models import TraceRecord


class InMemoryTracer:
    """Append-only in-memory store for trace records.

    Usage::

        tracer = InMemoryTracer()
        tracer.append(record)
        records = tracer.get_by_run(run_id)
    """

    def __init__(self) -> None:
        # run_id → ordered list of TraceRecord
        self._records: dict[str, list[TraceRecord]] = defaultdict(list)

    # ---------------------------------------------------------------- write

    def append(self, record: TraceRecord) -> None:
        """Persist a trace record.

        Args:
            record: The ``TraceRecord`` to store.  Must have a valid ``run_id``.
        """
        self._records[record.run_id].append(record)

    # ----------------------------------------------------------------- read

    def get_by_run(self, run_id: str) -> list[TraceRecord]:
        """Return all trace records for a given run, in append order.

        Args:
            run_id: The run whose records should be returned.

        Returns:
            Ordered list of ``TraceRecord`` objects; empty list if none found.
        """
        return list(self._records.get(run_id, []))

    def count(self, run_id: str | None = None) -> int:
        """Return the total number of stored records.

        Args:
            run_id: If supplied, count only records for that run.
        """
        if run_id is not None:
            return len(self._records.get(run_id, []))
        return sum(len(v) for v in self._records.values())

    def clear(self) -> None:
        """Remove all records — useful for test isolation."""
        self._records.clear()
