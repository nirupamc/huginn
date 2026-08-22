"""In-memory Task service / repository.

For M0A there is no persistent storage.  All tasks live in a plain dict
keyed by task ID.  This will be replaced by a proper persistence layer in
a later milestone.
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
    """Create and retrieve Tasks from in-memory storage.

    This service is intentionally simple — it is a thin wrapper around a
    dict.  No locking is implemented because FastAPI runs each request in a
    single async event loop thread for CPU-bound work.  A real persistence
    layer with proper transaction handling comes in a later milestone.
    """

    def __init__(self) -> None:
        self._store: dict[str, Task] = {}

    # ---------------------------------------------------------------- write

    def create(self, goal: str) -> Task:
        """Create a new Task from a goal string and persist it."""
        task = Task(goal=goal)
        self._store[task.id] = task
        return task

    # ----------------------------------------------------------------- read

    def get(self, task_id: str) -> Task:
        """Return the Task with the given ID or raise TaskNotFoundError."""
        task = self._store.get(task_id)
        if task is None:
            raise TaskNotFoundError(task_id)
        return task

    def list_all(self) -> list[Task]:
        """Return all tasks in insertion-like order."""
        return list(self._store.values())

    # -------------------------------------------------------- internal state

    def count(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        """Remove all tasks — useful for test isolation."""
        self._store.clear()


# ---------------------------------------------------------------------------
# Application-level singleton
# ---------------------------------------------------------------------------

task_service = TaskService()
