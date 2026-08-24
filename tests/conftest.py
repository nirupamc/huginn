"""Pytest configuration for Huginn.

M2: route the application's default database to a shared in-memory SQLite
database so the API/integration tests exercise the durable storage paths
(TaskService → repository → SQLAlchemy) without writing files to disk or
leaking state between processes.  Alembic migrations are still exercised
explicitly by the dedicated migration/persistence tests against temp files.
"""

from __future__ import annotations

import os

os.environ.setdefault("HUGINN_DATABASE_URL", "sqlite:///:memory:")
