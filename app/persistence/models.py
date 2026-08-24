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
