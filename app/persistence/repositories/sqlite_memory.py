"""SQLite-backed memory repository (M3)."""

from __future__ import annotations

from typing import Optional

from app.memory.models import MemoryRetrievalRecord, MemoryWriteRecord
from app.persistence.models import MemoryRetrievalORM, MemoryWriteORM


class SqliteMemoryRepository:
    def __init__(self, database) -> None:
        self._db = database

    # ----------------------------------------------------------- retrieval

    @staticmethod
    def _retrieval_to_orm(r: MemoryRetrievalRecord) -> MemoryRetrievalORM:
        return MemoryRetrievalORM(
            id=r.id,
            run_id=r.run_id,
            query=r.query,
            namespace=r.namespace,
            provider=r.provider,
            success=r.success,
            item_count=r.item_count,
            context_text=r.context_text,
            items_json=[i for i in r.items] if r.items else None,
            retrieved_at=r.retrieved_at,
            error=r.error,
            warning=r.warning,
        )

    @staticmethod
    def _retrieval_from_orm(orm: MemoryRetrievalORM) -> MemoryRetrievalRecord:
        return MemoryRetrievalRecord(
            id=orm.id,
            run_id=orm.run_id,
            query=orm.query,
            namespace=orm.namespace,
            provider=orm.provider,
            success=orm.success,
            item_count=orm.item_count,
            context_text=orm.context_text,
            items=orm.items_json if orm.items_json is not None else [],
            retrieved_at=orm.retrieved_at,
            error=orm.error,
            warning=orm.warning,
        )

    def save_retrieval(self, record: MemoryRetrievalRecord) -> MemoryRetrievalRecord:
        with self._db.Session() as session:
            orm = (
                session.query(MemoryRetrievalORM)
                .filter(MemoryRetrievalORM.run_id == record.run_id)
                .first()
            )
            if orm is None:
                orm = self._retrieval_to_orm(record)
                session.add(orm)
            else:
                orm.query = record.query
                orm.namespace = record.namespace
                orm.provider = record.provider
                orm.success = record.success
                orm.item_count = record.item_count
                orm.context_text = record.context_text
                orm.items_json = [i for i in record.items] if record.items else None
                orm.retrieved_at = record.retrieved_at
                orm.error = record.error
                orm.warning = record.warning
            session.commit()
        return record

    def get_retrieval(self, run_id: str) -> Optional[MemoryRetrievalRecord]:
        with self._db.Session() as session:
            orm = (
                session.query(MemoryRetrievalORM)
                .filter(MemoryRetrievalORM.run_id == run_id)
                .first()
            )
            if orm is None:
                return None
            return self._retrieval_from_orm(orm)

    # ----------------------------------------------------------- writes

    @staticmethod
    def _write_to_orm(w: MemoryWriteRecord) -> MemoryWriteORM:
        return MemoryWriteORM(
            id=w.id,
            run_id=w.run_id,
            provider=w.provider,
            success=w.success,
            event_id=w.event_id,
            event_role=w.event_role,
            event_content=w.event_content,
            metadata_json=w.metadata if w.metadata else None,
            written_at=w.written_at,
            error=w.error,
            latency_ms=w.latency_ms,
        )

    @staticmethod
    def _write_from_orm(orm: MemoryWriteORM) -> MemoryWriteRecord:
        return MemoryWriteRecord(
            id=orm.id,
            run_id=orm.run_id,
            provider=orm.provider,
            success=orm.success,
            event_id=orm.event_id,
            event_role=orm.event_role,
            event_content=orm.event_content,
            metadata=orm.metadata_json if orm.metadata_json is not None else {},
            written_at=orm.written_at,
            error=orm.error,
            latency_ms=orm.latency_ms,
        )

    def save_write(self, record: MemoryWriteRecord) -> MemoryWriteRecord:
        with self._db.Session() as session:
            session.add(self._write_to_orm(record))
            session.commit()
        return record

    def list_writes(self, run_id: str) -> list[MemoryWriteRecord]:
        with self._db.Session() as session:
            from app.persistence.models import MemoryWriteORM as _W

            orms = (
                session.query(_W)
                .filter(_W.run_id == run_id)
                .order_by(_W.written_at)
                .all()
            )
            return [self._write_from_orm(o) for o in orms]

    def clear(self) -> None:
        pass
