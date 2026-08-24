"""In-memory repository implementations (M2).

These preserve the exact behaviour of the original ``TaskService`` /
``RunService`` in-memory stores and are used as the default for fast unit
tests.  Domain objects are stored by identity, so mutating a returned object
persists automatically (``save`` is effectively a no-op).
"""

from __future__ import annotations

from typing import Optional

from app.tasks.models import Run, RunStatus, Step, Task


class InMemoryTaskRepository:
    def __init__(self) -> None:
        self._store: dict[str, Task] = {}

    def create(self, task: Task) -> Task:
        self._store[task.id] = task
        return task

    def get(self, task_id: str) -> Task:
        from app.tasks.service import TaskNotFoundError

        task = self._store.get(task_id)
        if task is None:
            raise TaskNotFoundError(task_id)
        return task

    def save(self, task: Task) -> Task:
        # Identity store — the live object is already the canonical state.
        self._store[task.id] = task
        return task

    def list_all(self) -> list[Task]:
        return list(self._store.values())

    def clear(self) -> None:
        self._store.clear()


class InMemoryRunRepository:
    def __init__(self) -> None:
        self._runs: dict[str, Run] = {}

    def create(self, run: Run) -> Run:
        self._runs[run.id] = run
        return run

    def get(self, run_id: str) -> Run:
        from app.runs.service import RunNotFoundError

        run = self._runs.get(run_id)
        if run is None:
            raise RunNotFoundError(run_id)
        return run

    def save(self, run: Run) -> Run:
        self._runs[run.id] = run
        return run

    def list_by_task(self, task_id: str) -> list[Run]:
        return [r for r in self._runs.values() if r.task_id == task_id]

    def clear(self) -> None:
        self._runs.clear()


class InMemoryStepRepository:
    def __init__(self) -> None:
        # run_id -> ordered list of Step
        self._steps: dict[str, list[Step]] = {}

    def create(self, step: Step) -> Step:
        self._steps.setdefault(step.run_id, []).append(step)
        return step

    def save(self, step: Step) -> Step:
        # Identity store — already persisted.
        self._steps.setdefault(step.run_id, [])
        return step

    def list_by_run(self, run_id: str) -> list[Step]:
        return list(self._steps.get(run_id, []))

    def clear(self) -> None:
        self._steps.clear()


class InMemoryTraceRepository:
    def __init__(self) -> None:
        from collections import defaultdict

        self._records: dict[str, list] = defaultdict(list)

    def add(self, record: object) -> object:
        run_id = getattr(record, "run_id", None)
        self._records[run_id].append(record)
        return record

    def list_by_run(self, run_id: str) -> list:
        return list(self._records.get(run_id, []))

    def clear(self) -> None:
        self._records.clear()
