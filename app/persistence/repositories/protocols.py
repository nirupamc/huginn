"""Repository contracts (M2).

Small, explicit protocols describing the persistence operations the rest of
Huginn needs.  Concrete implementations live in ``inmemory.py`` (fast unit
tests) and ``sqlite.py`` (durable production storage).

The engine never talks to SQLAlchemy directly — it only depends on these
contracts (via the ``*Service`` wrappers and ``Tracer``).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.tasks.models import Run, Step, Task


@runtime_checkable
class TaskRepository(Protocol):
    def create(self, task: Task) -> Task: ...
    def get(self, task_id: str) -> Task: ...
    def save(self, task: Task) -> Task: ...
    def list_all(self) -> list[Task]: ...


@runtime_checkable
class RunRepository(Protocol):
    def create(self, run: Run) -> Run: ...
    def get(self, run_id: str) -> Run: ...
    def save(self, run: Run) -> Run: ...
    def list_by_task(self, task_id: str) -> list[Run]: ...


@runtime_checkable
class StepRepository(Protocol):
    def create(self, step: Step) -> Step: ...
    def save(self, step: Step) -> Step: ...
    def list_by_run(self, run_id: str) -> list[Step]: ...


@runtime_checkable
class TraceRepository(Protocol):
    def add(self, record: object) -> object: ...
    def list_by_run(self, run_id: str) -> list[object]: ...
