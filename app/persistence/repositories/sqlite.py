"""SQLite-backed repository implementations (M2).

Each repository opens a short-lived session per operation, converts between
the Pydantic domain models and the SQLAlchemy ORM rows, and commits.  All
reads return freshly rehydrated domain objects so callers never hold stale
references across processes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from app.persistence.models import RunORM, StepORM, TaskORM, TraceORM
from app.tasks.models import Run, RunStatus, Step, Task


def _dt(value: Optional[datetime]) -> Any:
    return value


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------


class SqliteTaskRepository:
    def __init__(self, database) -> None:
        self._db = database

    def _to_orm(self, task: Task) -> TaskORM:
        return TaskORM(
            id=task.id,
            goal=task.goal,
            status=task.status.value,
            created_at=task.created_at,
            updated_at=task.updated_at,
        )

    @staticmethod
    def _from_orm(orm: TaskORM) -> Task:
        return Task(
            id=orm.id,
            goal=orm.goal,
            status=TaskStatus_from(orm.status),
            created_at=orm.created_at,
            updated_at=orm.updated_at,
        )

    def create(self, task: Task) -> Task:
        with self._db.Session() as session:
            session.add(self._to_orm(task))
            session.commit()
        return task

    def get(self, task_id: str) -> Task:
        from app.tasks.service import TaskNotFoundError

        with self._db.Session() as session:
            orm = session.get(TaskORM, task_id)
            if orm is None:
                raise TaskNotFoundError(task_id)
            return self._from_orm(orm)

    def save(self, task: Task) -> Task:
        with self._db.Session() as session:
            orm = session.get(TaskORM, task.id)
            if orm is None:
                orm = TaskORM(id=task.id)
                session.add(orm)
            orm.goal = task.goal
            orm.status = task.status.value
            orm.created_at = task.created_at
            orm.updated_at = task.updated_at
            session.commit()
        return task

    def list_all(self) -> list[Task]:
        with self._db.Session() as session:
            return [self._from_orm(o) for o in session.query(TaskORM).all()]


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


class SqliteRunRepository:
    def __init__(self, database) -> None:
        self._db = database

    @staticmethod
    def _to_orm(run: Run) -> RunORM:
        return RunORM(
            id=run.id,
            task_id=run.task_id,
            status=run.status.value,
            started_at=run.started_at,
            finished_at=run.finished_at,
            error=run.error,
            selected_provider=run.selected_provider,
            selected_model=run.selected_model,
            routing_policy=run.routing_policy,
            routing_reason=run.routing_reason,
            routing_metadata=run.routing_metadata,
        )

    @staticmethod
    def _from_orm(orm: RunORM) -> Run:
        return Run(
            id=orm.id,
            task_id=orm.task_id,
            status=RunStatus_from(orm.status),
            started_at=orm.started_at,
            finished_at=orm.finished_at,
            error=orm.error,
            selected_provider=orm.selected_provider,
            selected_model=orm.selected_model,
            routing_policy=orm.routing_policy,
            routing_reason=orm.routing_reason,
            routing_metadata=orm.routing_metadata,
        )

    def create(self, run: Run) -> Run:
        with self._db.Session() as session:
            session.add(self._to_orm(run))
            session.commit()
        return run

    def get(self, run_id: str) -> Run:
        from app.runs.service import RunNotFoundError

        with self._db.Session() as session:
            orm = session.get(RunORM, run_id)
            if orm is None:
                raise RunNotFoundError(run_id)
            return self._from_orm(orm)

    def save(self, run: Run) -> Run:
        with self._db.Session() as session:
            orm = session.get(RunORM, run.id)
            if orm is None:
                orm = RunORM(id=run.id)
                session.add(orm)
            orm.task_id = run.task_id
            orm.status = run.status.value
            orm.started_at = run.started_at
            orm.finished_at = run.finished_at
            orm.error = run.error
            orm.selected_provider = run.selected_provider
            orm.selected_model = run.selected_model
            orm.routing_policy = run.routing_policy
            orm.routing_reason = run.routing_reason
            orm.routing_metadata = run.routing_metadata
            session.commit()
        return run

    def list_by_task(self, task_id: str) -> list[Run]:
        with self._db.Session() as session:
            orms = (
                session.query(RunORM)
                .filter(RunORM.task_id == task_id)
                .order_by(RunORM.started_at)
                .all()
            )
            return [self._from_orm(o) for o in orms]


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


class SqliteStepRepository:
    def __init__(self, database) -> None:
        self._db = database

    @staticmethod
    def _to_orm(step: Step) -> StepORM:
        return StepORM(
            id=step.id,
            run_id=step.run_id,
            step_number=step.step_number,
            created_at=step.created_at,
            model_output=step.model_output,
            parsed_action=step.parsed_action,
            tool_name=step.tool_name,
            tool_arguments=step.tool_arguments,
            observation=step.observation,
            tool_success=step.tool_success,
            tool_error=step.tool_error,
            tool_error_code=step.tool_error_code,
        )

    @staticmethod
    def _from_orm(orm: StepORM) -> Step:
        return Step(
            id=orm.id,
            run_id=orm.run_id,
            step_number=orm.step_number,
            created_at=orm.created_at,
            model_output=orm.model_output,
            parsed_action=orm.parsed_action,
            tool_name=orm.tool_name,
            tool_arguments=orm.tool_arguments,
            observation=orm.observation,
            tool_success=orm.tool_success,
            tool_error=orm.tool_error,
            tool_error_code=orm.tool_error_code,
        )

    def create(self, step: Step) -> Step:
        with self._db.Session() as session:
            session.add(self._to_orm(step))
            session.commit()
        return step

    def save(self, step: Step) -> Step:
        with self._db.Session() as session:
            orm = session.get(StepORM, step.id)
            if orm is None:
                orm = StepORM(id=step.id)
                session.add(orm)
            orm.run_id = step.run_id
            orm.step_number = step.step_number
            orm.created_at = step.created_at
            orm.model_output = step.model_output
            orm.parsed_action = step.parsed_action
            orm.tool_name = step.tool_name
            orm.tool_arguments = step.tool_arguments
            orm.observation = step.observation
            orm.tool_success = step.tool_success
            orm.tool_error = step.tool_error
            orm.tool_error_code = step.tool_error_code
            session.commit()
        return step

    def list_by_run(self, run_id: str) -> list[Step]:
        with self._db.Session() as session:
            orms = (
                session.query(StepORM)
                .filter(StepORM.run_id == run_id)
                .order_by(StepORM.step_number)
                .all()
            )
            return [self._from_orm(o) for o in orms]


# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------


class SqliteTraceRepository:
    def __init__(self, database) -> None:
        self._db = database

    @staticmethod
    def _to_orm(record) -> TraceORM:
        return TraceORM(
            id=record.id,
            task_id=record.task_id,
            run_id=record.run_id,
            step_number=record.step_number,
            timestamp=record.timestamp,
            model_input=record.model_input,
            model_output=record.model_output,
            parsed_action=record.parsed_action,
            tool_name=record.tool_name,
            tool_arguments=record.tool_arguments,
            tool_result=record.tool_result,
            tool_error=record.tool_error,
            tool_error_code=record.tool_error_code,
            tool_attempt_count=record.tool_attempt_count,
            tool_total_latency_ms=record.tool_total_latency_ms,
            tool_success=record.tool_success,
            latency_ms=record.latency_ms,
        )

    @staticmethod
    def _from_orm(orm: TraceORM):
        from app.tracing.models import TraceRecord

        return TraceRecord(
            id=orm.id,
            task_id=orm.task_id,
            run_id=orm.run_id,
            step_number=orm.step_number,
            timestamp=orm.timestamp,
            model_input=orm.model_input,
            model_output=orm.model_output,
            parsed_action=orm.parsed_action,
            tool_name=orm.tool_name,
            tool_arguments=orm.tool_arguments,
            tool_result=orm.tool_result,
            tool_error=orm.tool_error,
            tool_error_code=orm.tool_error_code,
            tool_attempt_count=orm.tool_attempt_count,
            tool_total_latency_ms=orm.tool_total_latency_ms,
            tool_success=orm.tool_success,
            latency_ms=orm.latency_ms,
        )

    def add(self, record) -> object:
        with self._db.Session() as session:
            session.add(self._to_orm(record))
            session.commit()
        return record

    def save(self, record) -> object:
        """Upsert a trace record by id (M4 — updates pause-time traces)."""
        with self._db.Session() as session:
            orm = session.get(TraceORM, record.id)
            if orm is None:
                session.add(self._to_orm(record))
            else:
                updated = self._to_orm(record)
                for attr in (
                    "task_id", "run_id", "step_number", "timestamp",
                    "model_input", "model_output", "parsed_action",
                    "tool_name", "tool_arguments", "tool_result", "tool_error",
                    "tool_error_code", "tool_attempt_count",
                    "tool_total_latency_ms", "tool_success", "latency_ms",
                ):
                    setattr(orm, attr, getattr(updated, attr))
            session.commit()
        return record

    def list_by_run(self, run_id: str) -> list:
        with self._db.Session() as session:
            orms = (
                session.query(TraceORM)
                .filter(TraceORM.run_id == run_id)
                .order_by(TraceORM.step_number, TraceORM.id)
                .all()
            )
            return [self._from_orm(o) for o in orms]


# ---------------------------------------------------------------------------
# Local enum helpers (avoid top-level circular imports with tasks.models)
# ---------------------------------------------------------------------------


def TaskStatus_from(value: str):
    from app.tasks.models import TaskStatus

    return TaskStatus(value)


def RunStatus_from(value: str):
    from app.tasks.models import RunStatus

    return RunStatus(value)
