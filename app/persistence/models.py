"""SQLAlchemy ORM models for durable Huginn state (M2).

These models are the single durable source of truth for Tasks, Runs, Steps
and Traces.  Domain models in ``app.tasks.models`` / ``app.tracing.models``
are converted to / from these ORM rows by the repository layer.

Schema summary (see ``alembic/versions`` for the authoritative migration):

* tasks   — id (PK), goal, status, created_at, updated_at
* runs    — id (PK), task_id (FK->tasks), status, started_at,
             finished_at, error
* steps   — id (PK), run_id (FK->runs), step_number, created_at,
             model_output, parsed_action(JSON), tool_name, tool_arguments(JSON),
             observation, tool_success, tool_error, tool_error_code
             UNIQUE(run_id, step_number)
* traces  — id (PK), task_id (idx), run_id (idx), step_number, timestamp,
             model_input(JSON), model_output, parsed_action(JSON),
             tool_name, tool_arguments(JSON), tool_result, tool_error,
             tool_error_code, tool_attempt_count, tool_total_latency_ms,
             tool_success, latency_ms
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all Huginn ORM models."""


class TaskORM(Base):
    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class RunORM(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    task_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("tasks.id"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # M8 — persisted routing decision (so resumes reuse the same provider/model)
    selected_provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    selected_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    routing_policy: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    routing_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    routing_metadata: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)


class StepORM(Base):
    __tablename__ = "steps"
    __table_args__ = (
        UniqueConstraint("run_id", "step_number", name="uq_step_run_number"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("runs.id"), nullable=False, index=True
    )
    step_number: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    model_output: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    parsed_action: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    tool_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    tool_arguments: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    observation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tool_success: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    tool_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tool_error_code: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)


class TraceORM(Base):
    __tablename__ = "traces"
    __table_args__ = (
        Index("ix_trace_task_id", "task_id"),
        Index("ix_trace_run_id", "run_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(36), nullable=False)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False)
    step_number: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    model_input: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    model_output: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    parsed_action: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    tool_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    tool_arguments: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    tool_result: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tool_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tool_error_code: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    tool_attempt_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tool_total_latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tool_success: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)

    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class MemoryRetrievalORM(Base):
    """M3 — a snapshot of one memory retrieval for a Run.

    Stored so resumes can reuse the *same* memory context without re-querying
    the memory provider.  The provider owns long-term memory; this table only
    records the integration state.
    """

    __tablename__ = "memory_retrievals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("runs.id"), nullable=False, index=True
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    namespace: Mapped[str] = mapped_column(String(64), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False, default="none")
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    item_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    context_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    items_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    warning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class MemoryWriteORM(Base):
    """M3 — the outcome of a completion-event write to the memory provider."""

    __tablename__ = "memory_writes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("runs.id"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column(String(32), nullable=False, default="none")
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    event_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    event_role: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    event_content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    written_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class ApprovalRequestORM(Base):
    """M4 — a persisted human-decision request bound to one exact tool action.

    The tool_name / tool_arguments snapshot is immutable after creation so a
    human always approves the exact action they saw.
    """

    __tablename__ = "approval_requests"
    __table_args__ = (
        Index("ix_approval_requests_run_id", "run_id"),
        Index("ix_approval_requests_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(36), ForeignKey("tasks.id"), nullable=False)
    run_id: Mapped[str] = mapped_column(String(36), ForeignKey("runs.id"), nullable=False)
    step_number: Mapped[int] = mapped_column(Integer, nullable=False)
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_arguments: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    decision: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    decision_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    policy_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    risk_level: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    tool_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    decided_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class TelemetryEventORM(Base):
    """M5 — one durable operational event on a Run's timeline.

    ``sequence`` is a database-wide monotonic insertion counter assigned by
    the repository; it is the authoritative ordering key (causal order across
    process restarts).  ``payload`` is redacted JSON — event-specific details
    live there instead of dozens of columns.
    """

    __tablename__ = "telemetry_events"
    __table_args__ = (
        UniqueConstraint("sequence", name="uq_telemetry_sequence"),
        Index("ix_telemetry_run_id", "run_id"),
        Index("ix_telemetry_task_id", "task_id"),
        Index("ix_telemetry_event_type", "event_type"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(36), nullable=False)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False)
    step_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(48), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    duration_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    success: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(48), nullable=True)
    payload: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)


# ---------------------------------------------------------------------------
# M6 — evaluation & benchmarking
# ---------------------------------------------------------------------------


class EvaluationRunORM(Base):
    """M6 — one execution of a whole benchmark suite.

    ``suite_hash`` (SHA-256 of the suite file bytes) plus the captured
    runtime/model ``config_json`` give every evaluation stable provenance so
    comparisons remain meaningful as suites evolve.
    """

    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index("ix_evaluation_runs_suite_id", "suite_id"),
        Index("ix_evaluation_runs_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    suite_id: Mapped[str] = mapped_column(String(128), nullable=False)
    suite_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0")
    suite_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    git_commit: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="PENDING")
    repetitions: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    config_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class EvaluationCaseRunORM(Base):
    """M6 — one case × repetition bound to its own Task/Run."""

    __tablename__ = "evaluation_case_runs"
    __table_args__ = (
        Index("ix_evaluation_case_runs_evaluation_run_id", "evaluation_run_id"),
        UniqueConstraint(
            "evaluation_run_id", "case_id", "repetition",
            name="uq_eval_case_repetition",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    evaluation_run_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_runs.id"), nullable=False
    )
    case_id: Mapped[str] = mapped_column(String(128), nullable=False)
    repetition: Mapped[int] = mapped_column(Integer, nullable=False)
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    task_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    run_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    failure_category: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    failure_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    steps_executed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    allowed_tools_json: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)

    # M8 — routing provenance: which policy selected which provider/model for
    # this execution.  None when routing was inactive (plain ModelProvider).
    routing_policy: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    selected_provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    selected_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    routing_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    routing_category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)


class EvaluationCheckORM(Base):
    """M6 — one criterion verdict with evidence, tied to a CaseExecution."""

    __tablename__ = "evaluation_checks"
    __table_args__ = (
        Index("ix_evaluation_checks_case_execution_id", "case_execution_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    case_execution_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_case_runs.id"), nullable=False
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    evaluator_type: Mapped[str] = mapped_column(String(40), nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    expected_json: Mapped[Optional[dict | list | str | int | float | bool]] = mapped_column(JSON, nullable=True)
    actual_json: Mapped[Optional[dict | list | str | int | float | bool]] = mapped_column(JSON, nullable=True)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
