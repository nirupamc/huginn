"""Task service / repository wrapper (M2).

The service is the single in-process API the engine and API layer use.  It
delegates durable storage to a ``TaskRepository``.  With no repository
supplied it defaults to an in-memory implementation, preserving the original
M0A behaviour for fast unit tests.
"""

from __future__ import annotations

from typing import Optional

from app.tasks.models import Task


class TaskNotFoundError(Exception):
    """Raised when a requested Task does not exist."""

    def __init__(self, task_id: str) -> None:
        super().__init__(f"Task not found: {task_id}")
        self.task_id = task_id


class TaskService:
    """Create and retrieve Tasks.

    A ``Task`` is the top-level goal.  The service keeps the live domain
    object so callers can mutate it (``task.mark_running()``) and then call
    :meth:`save` to flush the new state to durable storage.
    """

    def __init__(self, repository: Optional["object"] = None) -> None:
        if repository is None:
            from app.persistence.repositories.inmemory import InMemoryTaskRepository

            repository = InMemoryTaskRepository()
        self._repo = repository

    # ---------------------------------------------------------------- write

    def create(self, goal: str) -> Task:
        """Create a new Task from a goal string and persist it."""
        task = Task(goal=goal)
        return self._repo.create(task)

    def save(self, task: Task) -> Task:
        """Persist any mutations made to *task* (status, timestamps, …)."""
        return self._repo.save(task)

    # ----------------------------------------------------------------- read

    def get(self, task_id: str) -> Task:
        """Return the Task with the given ID or raise TaskNotFoundError."""
        return self._repo.get(task_id)

    def list_all(self) -> list[Task]:
        """Return all tasks."""
        return self._repo.list_all()

    # -------------------------------------------------------- internal state

    def count(self) -> int:
        return len(self._repo.list_all())

    def clear(self) -> None:
        """Remove all tasks — useful for test isolation.

        Note: the repository abstraction has no bulk-delete contract, so this
        only clears the in-memory default repository.  Tests that need a clean
        slate should create a fresh service / database instead.
        """
        if hasattr(self._repo, "clear"):
            self._repo.clear()


# ---------------------------------------------------------------------------
# Application-level singleton (in-memory — preserved for backward compat)
# ---------------------------------------------------------------------------

task_service = TaskService()
