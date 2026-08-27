"""Application context for durable (SQLite-backed) Huginn deployments (M2).

A :class:`AppContext` bundles the repository-backed services and tracer that
the engine, CLI and API all share within a single process.  Building a context
from a file-based database URL runs the Alembic migration exactly once at
startup, guaranteeing the schema exists before any work begins.
"""

from __future__ import annotations

from typing import Optional

from app.approvals.service import ApprovalService
from app.persistence.db import Database
from app.persistence.repositories.memory import InMemoryMemoryRepository
from app.persistence.repositories.sqlite import (
    SqliteRunRepository,
    SqliteStepRepository,
    SqliteTaskRepository,
    SqliteTraceRepository,
)
from app.persistence.repositories.sqlite_approval import SqliteApprovalRepository
from app.persistence.repositories.sqlite_memory import SqliteMemoryRepository
from app.persistence.repositories.sqlite_telemetry import SqliteTelemetryRepository
from app.runs.service import RunService
from app.tasks.service import TaskService
from app.telemetry.service import TelemetryService
from app.tracing.tracer import SqliteTracer


class AppContext:
    """Holds the durable services/tracer for one process bound to one DB."""

    def __init__(
        self,
        database: Database,
        task_service: TaskService,
        run_service: RunService,
        tracer: SqliteTracer,
        memory_provider: "object",
        memory_service: "object",
        approval_service: "object",
        approval_policy: "object",
        telemetry_service: "object | None" = None,
        mcp_manager: "object | None" = None,
        routed_provider: "object | None" = None,
    ) -> None:
        self.database = database
        self.task_service = task_service
        self.run_service = run_service
        self.tracer = tracer
        self.memory_provider = memory_provider
        self.memory_service = memory_service
        self.approval_service = approval_service
        self.approval_policy = approval_policy
        self.telemetry_service = telemetry_service or TelemetryService()
        # M7 — optional MCP manager (None ⇒ MCP inactive; zero behaviour change)
        self.mcp_manager = mcp_manager
        # M8 — routed model provider (None ⇒ caller must supply a provider)
        self.routed_provider = routed_provider

    def build_engine(
        self,
        provider=None,
        limits=None,
        *,
        memory_provider=None,
        workspace_path=None,
    ):
        """Construct an :class:`AgentEngine` wired to this context's services.

        The optional overrides exist for evaluation/benchmark orchestration
        (M6): they inject a different model boundary or an isolated workspace
        without introducing any benchmark-specific branches into the runtime.
        MCP tools are NOT attached here — use :meth:`abuild_engine` when
        configured MCP servers should be available.
        """
        provider = provider or self.routed_provider
        if provider is None:
            raise RuntimeError("No model provider available (MCP/routing not configured?)")
        registry = self._build_registry(workspace_path)
        executor = self._build_executor(registry, limits)
        return self._engine_for(registry, executor, provider, limits, memory_provider)

    async def abuild_engine(
        self,
        provider=None,
        limits=None,
        *,
        memory_provider=None,
        workspace_path=None,
        include_mcp: bool = True,
    ):
        """Async engine construction that attaches configured MCP tools (M7).

        When an MCP manager is present and ``include_mcp`` is true, enabled
        servers are discovered and their tools registered as ordinary
        adapters before the engine is built.  Offline optional servers
        degrade gracefully; required-server failures propagate.
        """
        provider = provider or self.routed_provider
        if provider is None:
            raise RuntimeError("No model provider available (MCP/routing not configured?)")
        registry = self._build_registry(workspace_path)
        if include_mcp and self.mcp_manager is not None:
            from app.mcp.integration import attach_mcp_tools

            await attach_mcp_tools(self.mcp_manager, registry)
        executor = self._build_executor(registry, limits)
        return self._engine_for(registry, executor, provider, limits, memory_provider)

    # ------------------------------------------------------------------ private

    def _build_registry(self, workspace_path=None):
        from app.runtime.wiring import build_standard_registry

        return build_standard_registry(workspace_path)

    def _build_executor(self, registry, limits):
        from app.runtime.wiring import build_standard_executor

        return build_standard_executor(registry, limits)

    def _engine_for(self, registry, executor, provider, limits, memory_provider):
        from app.runtime.engine import AgentEngine

        return AgentEngine(
            provider=provider,
            registry=registry,
            executor=executor,
            task_service=self.task_service,
            run_service=self.run_service,
            tracer=self.tracer,
            memory_provider=memory_provider or self.memory_provider,
            memory_service=self.memory_service,
            approval_service=self.approval_service,
            approval_policy=self.approval_policy,
            telemetry_service=self.telemetry_service,
            limits=limits,
        )


def build_app_context(database_url: Optional[str] = None) -> AppContext:
    """Build a durable application context from a database URL (or settings)."""
    from app.config import settings
    from app.memory.factory import build_memory_provider
    from app.memory.service import MemoryService

    url = database_url or settings.database_url
    database = Database(url)
    task_repo = SqliteTaskRepository(database)
    run_repo = SqliteRunRepository(database)
    step_repo = SqliteStepRepository(database)
    trace_repo = SqliteTraceRepository(database)
    memory_repo = SqliteMemoryRepository(database)
    approval_repo = SqliteApprovalRepository(database)
    telemetry_repo = SqliteTelemetryRepository(database)

    task_service = TaskService(task_repo)
    run_service = RunService(run_repo, step_repo)
    tracer = SqliteTracer(trace_repo)
    memory_provider = build_memory_provider(settings)
    memory_service = MemoryService(memory_repo)
    telemetry_service = TelemetryService(telemetry_repo)

    if settings.approvals_enabled:
        # ``None`` lets the engine build a MetadataApprovalPolicy bound to its
        # own tool registry (which is only known after build_engine()).
        approval_policy = None
    else:
        from app.approvals.service import AllowAllApprovalPolicy

        approval_policy = AllowAllApprovalPolicy()
    approval_service = ApprovalService(approval_repo)

    mcp_manager = _build_mcp_manager(settings, telemetry_service)

    routed_provider = _build_routed_provider(settings, database, telemetry_service)

    return AppContext(
        database,
        task_service,
        run_service,
        tracer,
        memory_provider,
        memory_service,
        approval_service,
        approval_policy,
        telemetry_service,
        mcp_manager,
        routed_provider,
    )


def _build_routed_provider(settings, database, telemetry_service):
    """Build the M8 routed model provider (§35).

    Invalid model configuration is a clear startup failure (§41).  A missing or
    empty configuration simply falls back to a single settings-derived provider
    (M7 parity) — zero behaviour change.
    """
    from app.routing.integration import build_routing_subsystem

    if not settings.models_config_path:
        # Routing explicitly disabled → registry/router still built for parity.
        registry, router, provider = build_routing_subsystem(
            settings, database, telemetry_service
        )
        return provider
    try:
        registry, router, provider = build_routing_subsystem(
            settings, database, telemetry_service
        )
    except Exception as exc:  # clear, early failure
        raise
    return provider


def _build_mcp_manager(settings, telemetry_service):
    """Build the MCP manager when servers are configured (M7).

    Invalid configuration is a clear startup failure (§54).  A missing or
    empty configuration simply leaves MCP inactive — zero behaviour change.
    """
    if not settings.mcp_config_path:
        return None
    from pathlib import Path

    config_path = Path(settings.mcp_config_path)
    if not config_path.exists():
        return None

    from app.mcp.config import load_mcp_config
    from app.mcp.manager import MCPManager

    configs = load_mcp_config(config_path)   # raises MCPConfigError clearly
    if not configs:
        return None
    return MCPManager(configs, telemetry_service=telemetry_service)
