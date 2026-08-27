"""SQLite-backed evaluation repository (M6).

Persists EvaluationRunRecord / CaseExecution / CheckResult aggregates.
Case executions are stored with their checks in one transaction so a
persisted execution always carries its complete evidence set.
"""

from __future__ import annotations

import uuid
from typing import Optional

from app.evaluation.models import (
    CaseExecution,
    CheckResult,
    CriterionType,
    EvaluationRunRecord,
    EvaluationStatus,
    ExecutionMode,
    FailureCategory,
)
from app.evaluation.store import EvaluationNotFoundError
from app.persistence.models import (
    EvaluationCaseRunORM,
    EvaluationCheckORM,
    EvaluationRunORM,
)


def _criterion_type(value: str) -> CriterionType:
    return CriterionType(value)


class SqliteEvaluationRepository:
    def __init__(self, database) -> None:
        self._db = database

    # ------------------------------------------------------------ run level

    @staticmethod
    def _run_to_orm(record: EvaluationRunRecord) -> EvaluationRunORM:
        return EvaluationRunORM(
            id=record.id,
            suite_id=record.suite_id,
            suite_version=record.suite_version,
            suite_hash=record.suite_hash,
            git_commit=record.git_commit,
            started_at=record.started_at,
            finished_at=record.finished_at,
            status=record.status.value,
            repetitions=record.repetitions,
            config_json=record.config or None,
            error=record.error,
        )

    @staticmethod
    def _run_from_orm(orm: EvaluationRunORM) -> EvaluationRunRecord:
        return EvaluationRunRecord(
            id=orm.id,
            suite_id=orm.suite_id,
            suite_version=orm.suite_version,
            suite_hash=orm.suite_hash,
            git_commit=orm.git_commit,
            started_at=orm.started_at,
            finished_at=orm.finished_at,
            status=EvaluationStatus(orm.status),
            repetitions=orm.repetitions,
            config=orm.config_json or {},
            error=orm.error,
        )

    def create_evaluation_run(self, record: EvaluationRunRecord) -> EvaluationRunRecord:
        with self._db.Session() as session:
            session.add(self._run_to_orm(record))
            session.commit()
        return record

    def finish_evaluation_run(
        self,
        evaluation_run_id: str,
        *,
        status: EvaluationStatus,
        finished_at=None,
        error: str | None = None,
    ) -> EvaluationRunRecord:
        with self._db.Session() as session:
            orm = session.get(EvaluationRunORM, evaluation_run_id)
            if orm is None:
                raise EvaluationNotFoundError(evaluation_run_id)
            orm.status = status.value
            if finished_at is not None:
                orm.finished_at = finished_at
            else:
                from datetime import datetime, timezone

                orm.finished_at = datetime.now(tz=timezone.utc)
            if error is not None:
                orm.error = error
            session.commit()
            return self._run_from_orm(orm)

    def get_evaluation_run(self, evaluation_run_id: str) -> EvaluationRunRecord:
        with self._db.Session() as session:
            orm = session.get(EvaluationRunORM, evaluation_run_id)
            if orm is None:
                raise EvaluationNotFoundError(evaluation_run_id)
            return self._run_from_orm(orm)

    def list_evaluation_runs(self) -> list[EvaluationRunRecord]:
        with self._db.Session() as session:
            orms = (
                session.query(EvaluationRunORM)
                .order_by(EvaluationRunORM.started_at)
                .all()
            )
            return [self._run_from_orm(o) for o in orms]

    # ------------------------------------------------------- case executions

    @staticmethod
    def _case_to_orm(execution: CaseExecution) -> EvaluationCaseRunORM:
        return EvaluationCaseRunORM(
            id=execution.id,
            evaluation_run_id=execution.evaluation_run_id,
            case_id=execution.case_id,
            repetition=execution.repetition,
            mode=execution.mode.value,
            task_id=execution.task_id,
            run_id=execution.run_id,
            started_at=execution.started_at,
            finished_at=execution.finished_at,
            duration_ms=execution.duration_ms,
            success=execution.success,
            score=execution.score,
            failure_category=(
                execution.failure_category.value
                if execution.failure_category
                else None
            ),
            failure_reason=execution.failure_reason,
            steps_executed=execution.steps_executed,
            allowed_tools_json=execution.allowed_tools,
            routing_policy=execution.routing_policy,
            selected_provider=execution.selected_provider,
            selected_model=execution.selected_model,
            routing_reason=execution.routing_reason,
            routing_category=execution.routing_category,
        )

    @staticmethod
    def _case_from_orm(
        orm: EvaluationCaseRunORM, checks: list[CheckResult]
    ) -> CaseExecution:
        return CaseExecution(
            id=orm.id,
            evaluation_run_id=orm.evaluation_run_id,
            case_id=orm.case_id,
            repetition=orm.repetition,
            mode=ExecutionMode(orm.mode),
            task_id=orm.task_id,
            run_id=orm.run_id,
            started_at=orm.started_at,
            finished_at=orm.finished_at,
            duration_ms=orm.duration_ms,
            success=orm.success,
            score=orm.score,
            failure_category=(
                FailureCategory(orm.failure_category)
                if orm.failure_category
                else None
            ),
            failure_reason=orm.failure_reason,
            steps_executed=orm.steps_executed,
            allowed_tools=orm.allowed_tools_json,
            routing_policy=orm.routing_policy,
            selected_provider=orm.selected_provider,
            selected_model=orm.selected_model,
            routing_reason=orm.routing_reason,
            checks=checks,
        )

    @staticmethod
    def _check_to_orm(check: CheckResult, case_execution_id: str, position: int) -> EvaluationCheckORM:
        expected = check.expected
        actual = check.actual
        return EvaluationCheckORM(
            id=str(uuid.uuid4()),
            case_execution_id=case_execution_id,
            position=position,
            evaluator_type=check.evaluator_type.value,
            passed=check.passed,
            required=check.required,
            expected_json=_json_safe(expected),
            actual_json=_json_safe(actual),
            message=check.message,
        )

    @staticmethod
    def _check_from_orm(orm: EvaluationCheckORM) -> CheckResult:
        return CheckResult(
            evaluator_type=_criterion_type(orm.evaluator_type),
            passed=orm.passed,
            required=orm.required,
            expected=orm.expected_json,
            actual=orm.actual_json,
            message=orm.message or "",
        )

    def save_case_execution(self, execution: CaseExecution) -> CaseExecution:
        with self._db.Session() as session:
            session.add(self._case_to_orm(execution))
            for i, check in enumerate(execution.checks):
                session.add(self._check_to_orm(check, execution.id, i))
            session.commit()
        return execution

    def list_case_executions(self, evaluation_run_id: str) -> list[CaseExecution]:
        with self._db.Session() as session:
            case_orms = (
                session.query(EvaluationCaseRunORM)
                .filter(EvaluationCaseRunORM.evaluation_run_id == evaluation_run_id)
                .order_by(EvaluationCaseRunORM.case_id, EvaluationCaseRunORM.repetition)
                .all()
            )
            results: list[CaseExecution] = []
            for orm in case_orms:
                check_orms = (
                    session.query(EvaluationCheckORM)
                    .filter(EvaluationCheckORM.case_execution_id == orm.id)
                    .order_by(EvaluationCheckORM.position)
                    .all()
                )
                checks = [self._check_from_orm(c) for c in check_orms]
                results.append(self._case_from_orm(orm, checks))
            return results

    # --------------------------------------------------- M8 routing evidence

    def get_routing_evidence(
        self, provider_name: str, model_name: str | None, category: str | None
    ):
        """Aggregate M6 evaluation evidence for one provider/model/category.

        Filtering is by the persisted per-execution routing provenance
        (``selected_provider`` / ``selected_model``), NOT by the suite-level
        config JSON — so evidence is accurate even when the same suite was run
        against different model boundaries.
        """
        from app.evaluation.store import _aggregate_evidence

        with self._db.Session() as session:
            case_orms = (
                session.query(EvaluationCaseRunORM)
                .filter(EvaluationCaseRunORM.selected_provider == provider_name)
                .all()
            )
            case_runs: list[CaseExecution] = []
            for orm in case_orms:
                check_orms = (
                    session.query(EvaluationCheckORM)
                    .filter(EvaluationCheckORM.case_execution_id == orm.id)
                    .order_by(EvaluationCheckORM.position)
                    .all()
                )
                checks = [self._check_from_orm(c) for c in check_orms]
                case_runs.append(self._case_from_orm(orm, checks))
        if not case_runs:
            return None
        return _aggregate_evidence(case_runs, provider_name, model_name, category)

    def list_categories(self, provider_name: str, model_name: str) -> list[str]:
        """Distinct categories with persisted evidence for this provider/model."""
        with self._db.Session() as session:
            rows = (
                session.query(EvaluationCaseRunORM)
                .filter(EvaluationCaseRunORM.selected_provider == provider_name)
                .all()
            )
        cats: list[str] = []
        seen: set[str] = set()
        for orm in rows:
            cat = getattr(orm, "routing_category", None)
            if cat and cat not in seen:
                seen.add(cat)
                cats.append(cat)
        return sorted(cats)


def _json_safe(value):
    """Normalise evidence values into JSON-serialisable primitives."""
    from datetime import datetime as _dt
    from enum import Enum as _Enum

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, _Enum):
        return value.value
    if isinstance(value, _dt):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


_ = Optional
