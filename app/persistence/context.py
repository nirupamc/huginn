"""Application context for durable (SQLite-backed) Huginn deployments (M2).

A :class:`AppContext` bundles the repository-backed services and tracer that
the engine, CLI and API all share within a single process.  Building a context
from a file-based database URL runs the Alembic migration exactly once at
startup, guaranteeing the schema exists before any work begins.
"""

from __future__ import annotations

from typing import Optional

from app.persistence.db import Database
from app.persistence.repositories.sqlite import (
    SqliteRunRepository,
    SqliteStepRepository,
    SqliteTaskRepository,
    SqliteTraceRepository,
)
from app.runs.service import RunService
from app.tasks.service import TaskService
from app.tracing.tracer import SqliteTracer


class AppContext:
    """Holds the durable services/tracer for one process bound to one DB."""

    def __init__(
        self,
        database: Database,
        task_service: TaskService,
        run_service: RunService,
        tracer: SqliteTracer,
    ) -> None:
        self.database = database
        self.task_service = task_service
        self.run_service = run_service
        self.tracer = tracer

    def build_engine(self, provider, limits=None):
        """Construct an :class:`AgentEngine` wired to this context's services."""
        from app.runtime.engine import AgentEngine
        from app.runtime.wiring import build_standard_executor, build_standard_registry

        registry = build_standard_registry()
        executor = build_standard_executor(registry, limits)
        return AgentEngine(
            provider=provider,
            registry=registry,
            executor=executor,
            task_service=self.task_service,
            run_service=self.run_service,
            tracer=self.tracer,
            limits=limits,
        )


def build_app_context(database_url: Optional[str] = None) -> AppContext:
    """Build a durable application context from a database URL (or settings)."""
    from app.config import settings

    url = database_url or settings.database_url
    database = Database(url)
    task_repo = SqliteTaskRepository(database)
    run_repo = SqliteRunRepository(database)
    step_repo = SqliteStepRepository(database)
    trace_repo = SqliteTraceRepository(database)

    task_service = TaskService(task_repo)
    run_service = RunService(run_repo, step_repo)
    tracer = SqliteTracer(trace_repo)
    return AppContext(database, task_service, run_service, tracer)
