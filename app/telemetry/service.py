"""Telemetry repository + service (M5).

Follows the existing repository architecture:

* :class:`TelemetryService` is the engine/API-facing API.
* ``InMemoryTelemetryRepository`` — fast unit tests (default when no
  repository is supplied).
* ``SqliteTelemetryRepository`` — durable runtime implementation, wired in
  the application context.

**Failure semantics (§31 policy).**  Observability must not break execution:
``TelemetryService.record`` swallows repository failures after logging them.
Telemetry writes use their own transaction, never one shared with execution
state, so "log and continue" cannot corrupt Task/Run/Step/Approval state.
There is no broad silent ``except: pass`` — every failure is logged with the
event type and run id.

**Ordering.**  Repositories assign a strictly increasing per-database
``sequence`` on insert; all reads order by it.  The sequence is causal
insertion order across processes (SQLite file shared by CLI and API), which
is exactly what a restart-spanning timeline needs.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.telemetry.models import TelemetryEvent, TelemetryEventType
from app.telemetry.redaction import redact

logger = logging.getLogger("huginn.telemetry")


class InMemoryTelemetryRepository:
    """Insertion-ordered in-memory store."""

    def __init__(self) -> None:
        self._events: list[TelemetryEvent] = []
        self._next_seq = 1

    def _assign(self, event: TelemetryEvent) -> TelemetryEvent:
        event.sequence = self._next_seq
        self._next_seq += 1
        return event

    def add(self, event: TelemetryEvent) -> TelemetryEvent:
        self._events.append(self._assign(event))
        return event

    def list_by_run(self, run_id: str) -> list[TelemetryEvent]:
        return [e for e in self._events if e.run_id == run_id]

    def list_by_task(self, task_id: str) -> list[TelemetryEvent]:
        return [e for e in self._events if e.task_id == task_id]

    def get(self, event_id: str) -> TelemetryEvent:
        for e in self._events:
            if e.id == event_id:
                return e
        from app.telemetry.service import TelemetryEventNotFoundError

        raise TelemetryEventNotFoundError(event_id)

    def count_by_type(
        self,
        event_type: TelemetryEventType | str,
        run_id: str | None = None,
    ) -> int:
        wanted = getattr(event_type, "value", event_type)
        return sum(
            1
            for e in self._events
            if e.event_type.value == wanted and (run_id is None or e.run_id == run_id)
        )

    def clear(self) -> None:
        self._events.clear()
        self._next_seq = 1


class TelemetryEventNotFoundError(Exception):
    """Raised when a telemetry event id does not exist."""

    def __init__(self, event_id: str) -> None:
        super().__init__(f"Telemetry event not found: {event_id}")
        self.event_id = event_id


class TelemetryService:
    """Record and query the durable telemetry timeline.

    ``record`` applies secret redaction to the payload **before** handing the
    event to the repository, so no storage backend can persist unredacted
    credential-shaped values.  Recording failures are logged, never raised —
    see the module docstring for the deliberate policy.
    """

    def __init__(self, repository: Optional[object] = None) -> None:
        if repository is None:
            repository = InMemoryTelemetryRepository()
        self._repo = repository

    def record(self, event: TelemetryEvent) -> TelemetryEvent:
        """Redact and durably record one event. Never raises."""
        try:
            event.payload = redact(event.payload)
            return self._repo.add(event)
        except Exception as exc:  # noqa: BLE001 — observability must not break runs
            logger.warning(
                "telemetry.record failed  type=%s  run_id=%s  error=%r",
                getattr(event.event_type, "value", "?"),
                event.run_id,
                exc,
            )
            return event

    def list_by_run(self, run_id: str) -> list[TelemetryEvent]:
        events = self._repo.list_by_run(run_id)
        return sorted(events, key=lambda e: e.sequence or 0)

    def list_by_task(self, task_id: str) -> list[TelemetryEvent]:
        events = self._repo.list_by_task(task_id)
        return sorted(events, key=lambda e: e.sequence or 0)

    def get(self, event_id: str) -> TelemetryEvent:
        return self._repo.get(event_id)

    def count_by_type(
        self,
        event_type: TelemetryEventType | str,
        run_id: str | None = None,
    ) -> int:
        return self._repo.count_by_type(event_type, run_id=run_id)

    def clear(self) -> None:
        if hasattr(self._repo, "clear"):
            self._repo.clear()
