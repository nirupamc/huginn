"""Run and Step service / repository wrapper (M2).

Manages the lifecycle of Run and Step objects for a given execution.  All
durable state is delegated to a ``RunRepository`` (for Runs) and a
``StepRepository`` (for Steps).  With no repositories supplied it defaults to
in-memory implementations, preserving the original M0B behaviour.
"""

from __future__ import annotations

from typing import Optional

from app.tasks.models import Run, RunStatus, Step


class RunNotFoundError(Exception):
    """Raised when a requested Run does not exist."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"Run not found: {run_id}")
        self.run_id = run_id


class StepNotFoundError(Exception):
    """Raised when a requested Step does not exist within a Run."""

    def __init__(self, run_id: str, step_number: int) -> None:
        super().__init__(f"Step {step_number} not found in run {run_id}")
        self.run_id = run_id
        self.step_number = step_number


class RunService:
    """Create and manage Runs and their Steps.

    Step numbers are 1-based and scoped to the run.  A Run may be created,
    started, completed or failed; the service persists each transition via
    the repositories.
    """

    def __init__(
        self,
        run_repository: Optional["object"] = None,
        step_repository: Optional["object"] = None,
    ) -> None:
        if run_repository is None:
            from app.persistence.repositories.inmemory import InMemoryRunRepository

            run_repository = InMemoryRunRepository()
        if step_repository is None:
            from app.persistence.repositories.inmemory import InMemoryStepRepository

            step_repository = InMemoryStepRepository()
        self._run_repo = run_repository
        self._step_repo = step_repository

    # ------------------------------------------------------------------ Runs

    def create_run(self, task_id: str) -> Run:
        """Create a new PENDING Run for the given task and store it."""
        run = Run(task_id=task_id)
        return self._run_repo.create(run)

    def get_run(self, run_id: str) -> Run:
        """Return the Run with the given ID or raise RunNotFoundError."""
        return self._run_repo.get(run_id)

    def save(self, run: Run) -> Run:
        """Persist any mutations made to *run* (status, timestamps, error)."""
        return self._run_repo.save(run)

    def list_runs_for_task(self, task_id: str) -> list[Run]:
        """Return all Runs associated with *task_id*."""
        return self._run_repo.list_by_task(task_id)

    # ----------------------------------------------------------------- Steps

    def create_step(self, run_id: str) -> Step:
        """Create the next sequential Step for *run_id* and store it.

        Step numbers are 1-based and scoped to the run; the next number is
        computed from the persisted steps so resumption continues correctly.

        Raises:
            RunNotFoundError: If *run_id* does not exist.
        """
        if not self._run_repo_exists(run_id):
            raise RunNotFoundError(run_id)
        existing = self._step_repo.list_by_run(run_id)
        step = Step(run_id=run_id, step_number=len(existing) + 1)
        return self._step_repo.create(step)

    def save_step(self, step: Step) -> Step:
        """Persist any mutations made to *step*."""
        return self._step_repo.save(step)

    def get_steps(self, run_id: str) -> list[Step]:
        """Return all Steps for *run_id* in step-number order."""
        if not self._run_repo_exists(run_id):
            raise RunNotFoundError(run_id)
        return self._step_repo.list_by_run(run_id)

    def get_step(self, run_id: str, step_number: int) -> Step:
        """Return a single Step by (run_id, step_number).

        Raises:
            RunNotFoundError:  If the run does not exist.
            StepNotFoundError: If no step with that number exists.
        """
        for step in self.get_steps(run_id):
            if step.step_number == step_number:
                return step
        raise StepNotFoundError(run_id, step_number)

    # ----------------------------------------------------------- housekeeping

    def clear(self) -> None:
        """Remove all stored runs and steps — useful for test isolation."""
        if hasattr(self._run_repo, "clear"):
            self._run_repo.clear()
        if hasattr(self._step_repo, "clear"):
            self._step_repo.clear()

    def _run_repo_exists(self, run_id: str) -> bool:
        try:
            self._run_repo.get(run_id)
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Application-level singleton (in-memory — preserved for backward compat)
# ---------------------------------------------------------------------------

run_service = RunService()
