"""SQLite-backed telemetry repository (M5).

``sequence`` is assigned inside the insert transaction as
``COALESCE(MAX(sequence), 0) + 1`` — a database-wide monotonic counter that
keeps timelines causally ordered even across process restarts sharing the
same SQLite file.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import func

from app.persistence.models import TelemetryEventORM
from app.telemetry.models import TelemetryEvent, TelemetryEventType


class SqliteTelemetryRepository:
    def __init__(self, database) -> None:
        self._db = database

    @staticmethod
    def _to_orm(event: TelemetryEvent, sequence: int) -> TelemetryEventORM:
        return TelemetryEventORM(
            id=event.id,
            task_id=event.task_id,
            run_id=event.run_id,
            step_number=event.step_number,
            sequence=sequence,
            event_type=event.event_type.value if isinstance(event.event_type, TelemetryEventType) else str(event.event_type),
            timestamp=event.timestamp,
            duration_ms=event.duration_ms,
            success=event.success,
            error_code=event.error_code,
            payload=event.payload or None,
        )

    @staticmethod
    def _from_orm(orm: TelemetryEventORM) -> TelemetryEvent:
        return TelemetryEvent(
            id=orm.id,
            task_id=orm.task_id,
            run_id=orm.run_id,
            step_number=orm.step_number,
            event_type=TelemetryEventType(orm.event_type),
            timestamp=orm.timestamp,
            duration_ms=orm.duration_ms,
            success=orm.success,
            error_code=orm.error_code,
            payload=orm.payload or {},
            sequence=orm.sequence,
        )

    def add(self, event: TelemetryEvent) -> TelemetryEvent:
        with self._db.Session() as session:
            next_seq = (
                session.query(func.coalesce(func.max(TelemetryEventORM.sequence), 0)).scalar()
                + 1
            )
            session.add(self._to_orm(event, int(next_seq)))
            session.commit()
        return event

    def list_by_run(self, run_id: str) -> list[TelemetryEvent]:
        with self._db.Session() as session:
            orms = (
                session.query(TelemetryEventORM)
                .filter(TelemetryEventORM.run_id == run_id)
                .order_by(TelemetryEventORM.sequence)
                .all()
            )
            return [self._from_orm(o) for o in orms]

    def list_by_task(self, task_id: str) -> list[TelemetryEvent]:
        with self._db.Session() as session:
            orms = (
                session.query(TelemetryEventORM)
                .filter(TelemetryEventORM.task_id == task_id)
                .order_by(TelemetryEventORM.sequence)
                .all()
            )
            return [self._from_orm(o) for o in orms]

    def get(self, event_id: str) -> TelemetryEvent:
        from app.telemetry.service import TelemetryEventNotFoundError

        with self._db.Session() as session:
            orm = session.get(TelemetryEventORM, event_id)
            if orm is None:
                raise TelemetryEventNotFoundError(event_id)
            return self._from_orm(orm)

    def count_by_type(
        self,
        event_type: TelemetryEventType | str,
        run_id: Optional[str] = None,
    ) -> int:
        wanted = getattr(event_type, "value", str(event_type))
        with self._db.Session() as session:
            query = session.query(func.count(TelemetryEventORM.id)).filter(
                TelemetryEventORM.event_type == wanted
            )
            if run_id is not None:
                query = query.filter(TelemetryEventORM.run_id == run_id)
            return int(query.scalar() or 0)

    def clear(self) -> None:
        pass
