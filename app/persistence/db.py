"""Database engine/session factory (M2).

Wraps SQLAlchemy engine creation and schema initialisation.

* File-based URLs (e.g. ``sqlite:///./data/huginn.db``) are initialised with
  the Alembic migration so the migration is the authoritative schema source.
* In-memory URLs (``sqlite:///:memory:``) use a single shared connection
  (``StaticPool``) and are initialised directly from the ORM metadata, which
  is the only way to share an in-memory database across sessions.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from sqlalchemy import event
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger("huginn.persistence")


def is_memory_url(url: str) -> bool:
    """Return True for URLs that resolve to a shared in-memory SQLite DB."""
    return url in ("sqlite:///:memory:", ":memory:", "sqlite://") or url.endswith(
        ":memory:"
    )


def create_engine_for(url: str):
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    if is_memory_url(url):
        return create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return create_engine(url, connect_args={"check_same_thread": False}, future=True)


class Database:
    """Owns the SQLAlchemy engine and session factory for a database URL."""

    def __init__(self, database_url: str) -> None:
        self.url = database_url
        self.engine = create_engine_for(database_url)

        # Enable SQLite foreign-key enforcement on every new connection.
        @event.listens_for(self.engine, "connect")
        def _enable_fk(dbapi_conn, _record):  # pragma: no cover - driver hook
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        if is_memory_url(database_url):
            from app.persistence.models import Base

            Base.metadata.create_all(self.engine)
            logger.debug("In-memory SQLite initialised from ORM metadata")
        else:
            self._run_migrations()

        self.Session = sessionmaker(bind=self.engine, future=True)
        logger.info("Database ready  url=%s", database_url)

    # ------------------------------------------------------------------ private

    def _run_migrations(self) -> None:
        from alembic import command
        from alembic.config import Config

        base_dir = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        ini_path = os.path.join(base_dir, "alembic.ini")
        cfg = Config(ini_path)
        cfg.set_main_option("script_location", os.path.join(base_dir, "alembic"))
        cfg.set_main_option("sqlalchemy.url", self.url)
        command.upgrade(cfg, "head")
