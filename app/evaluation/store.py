"""Evaluation persistence — repository protocol + in-memory implementation.

The SQLite implementation lives in
``app.persistence.repositories.sqlite_evaluation`` following the existing
repository architecture (in-memory for fast tests, SQLite at runtime).
"""

from __future__ import annotations

from typing import Optional

from app.evaluation.models import (
    CaseExecution,
    EvaluationRunRecord,
    EvaluationStatus,
)


class EvaluationNotFoundError(Exception):
    def __init__(self, evaluation_run_id: str) -> None:
        super().__init__(f"Evaluation run not found: {evaluation_run_id}")
        self.evaluation_run_id = evaluation_run_id


class EvaluationRepository:
    """Storage contract for evaluation results."""

    def create_evaluation_run(self, record: EvaluationRunRecord) -> EvaluationRunRecord: ...
    def finish_evaluation_run(
        self,
        evaluation_run_id: str,
        *,
        status: EvaluationStatus,
        finished_at=None,
        error: str | None = None,
    ) -> EvaluationRunRecord: ...
    def save_case_execution(self, execution: CaseExecution) -> CaseExecution: ...
    def get_evaluation_run(self, evaluation_run_id: str) -> EvaluationRunRecord: ...
    def list_evaluation_runs(self) -> list[EvaluationRunRecord]: ...
    def list_case_executions(self, evaluation_run_id: str) -> list[CaseExecution]: ...
    def get_routing_evidence(
        self, provider_name: str, model_name: str | None, category: str | None
    ) -> "object | None":
        """Aggregated M6 evidence for one provider/model/category (M8)."""


class InMemoryEvaluationRepository(EvaluationRepository):
    """Insertion-ordered in-memory store (fast tests)."""

    def __init__(self) -> None:
        self._runs: dict[str, EvaluationRunRecord] = {}
        self._executions: dict[str, list[CaseExecution]] = {}

    def create_evaluation_run(self, record: EvaluationRunRecord) -> EvaluationRunRecord:
        self._runs[record.id] = record.model_copy()
        return record

    def finish_evaluation_run(
        self,
        evaluation_run_id: str,
        *,
        status: EvaluationStatus,
        finished_at=None,
        error: str | None = None,
    ) -> EvaluationRunRecord:
        from datetime import datetime, timezone

        record = self.get_evaluation_run(evaluation_run_id)
        record.status = status
        record.finished_at = finished_at or datetime.now(tz=timezone.utc)
        record.error = error
        return record

    def save_case_execution(self, execution: CaseExecution) -> CaseExecution:
        self._executions.setdefault(execution.evaluation_run_id, []).append(execution)
        return execution

    def get_evaluation_run(self, evaluation_run_id: str) -> EvaluationRunRecord:
        if evaluation_run_id not in self._runs:
            raise EvaluationNotFoundError(evaluation_run_id)
        return self._runs[evaluation_run_id]

    def list_evaluation_runs(self) -> list[EvaluationRunRecord]:
        return sorted(self._runs.values(), key=lambda r: r.started_at)

    def list_case_executions(self, evaluation_run_id: str) -> list[CaseExecution]:
        rows = self._executions.get(evaluation_run_id, [])
        return sorted(rows, key=lambda e: (e.case_id, e.repetition))

    def get_routing_evidence(
        self, provider_name: str, model_name: str | None, category: str | None
    ):
        from app.routing.models import BenchmarkSummary

        runs = [
            r for r in self._runs.values()
            if (r.config or {}).get("routing_provider") == provider_name
            and (model_name is None or (r.config or {}).get("routing_model") == model_name)
            and (category is None or (r.config or {}).get("routing_category") == category)
        ]
        if not runs:
            return None
        case_runs = []
        for r in runs:
            case_runs.extend(self._executions.get(r.id, []))
        if not case_runs:
            return None
        return _aggregate_evidence(case_runs, provider_name, model_name, category)


def get_repository_for_database(database) -> "object":
    """Return the durable repository for a :class:`Database` instance."""
    from app.persistence.repositories.sqlite_evaluation import SqliteEvaluationRepository

    return SqliteEvaluationRepository(database)


_ = Optional


def _aggregate_evidence(case_runs, provider_name: str, model_name: str | None, category: str | None):
    """Compute a :class:`BenchmarkSummary` from a list of CaseExecution rows.

    ``case_runs`` is expected to already be filtered to the requested
    provider/model/category (callers filter first); this helper only
    aggregates.  Filtering is repeated defensively here so the SQLite and
    in-memory evidence sources behave identically.
    """
    from app.routing.models import BenchmarkSummary

    filtered = [
        c for c in case_runs
        if (c.selected_provider == provider_name)
        and (model_name is None or c.selected_model == model_name)
        and (category is None or getattr(c, "routing_category", None) == category)
    ]
    total = len(filtered)
    successes = sum(1 for c in filtered if c.success)
    invalid = sum(
        1 for c in filtered
        if c.failure_category is not None and c.failure_category.value == "INVALID_ACTION"
    )
    latencies = [c.duration_ms for c in filtered if getattr(c, "duration_ms", None) is not None]
    return BenchmarkSummary(
        provider_name=provider_name,
        model_name=model_name or "",
        sample_count=total,
        success_rate=successes / total if total else 0.0,
        invalid_action_rate=invalid / total if total else 0.0,
        avg_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
        category=category,
    )
