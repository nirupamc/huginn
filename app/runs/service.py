"""In-memory Run and Step service.

Manages the lifecycle of Run and Step objects for a given execution.
All state is held in plain dicts — no persistence in M0B.

A RunService instance is created fresh for each HTTP request (or for each
engine invocation in tests) so there is no cross-request state pollution.
An application-level singleton is also exported for use by the API layer.
"""

from __future__ import annotations

from app.tasks.models import Run, RunStatus, Step


# ---------------------------------------------------------------------------
# Custom errors
# ---------------------------------------------------------------------------


class RunNotFoundError(Exception):
    """Raised when a requested Run does not exist."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"Run not found: {run_id}")
        self.run_id = run_id


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class RunService:
    """Create and manage Runs and their Steps in memory.

    One ``RunService`` instance is shared across the application.  Runs are
    keyed by their own ID; Steps are stored per-run in insertion order.
    """

    def __init__(self) -> None:
        self._runs: dict[str, Run] = {}
        # run_id → ordered list of Step objects
        self._steps: dict[str, list[Step]] = {}

    # ------------------------------------------------------------------ Runs

    def create_run(self, task_id: str) -> Run:
        """Create a new PENDING Run for the given task and store it."""
        run = Run(task_id=task_id)
        self._runs[run.id] = run
        self._steps[run.id] = []
        return run

    def get_run(self, run_id: str) -> Run:
        """Return the Run with the given ID.

        Raises:
            RunNotFoundError: If no run with that ID exists.
        """
        run = self._runs.get(run_id)
        if run is None:
            raise RunNotFoundError(run_id)
        return run

    def list_runs_for_task(self, task_id: str) -> list[Run]:
        """Return all Runs associated with *task_id*, in creation order."""
        return [r for r in self._runs.values() if r.task_id == task_id]

    # ----------------------------------------------------------------- Steps

    def create_step(self, run_id: str) -> Step:
        """Create the next sequential Step for *run_id* and store it.

        Step numbers are 1-based and scoped to the run.

        Raises:
            RunNotFoundError: If *run_id* does not exist.
        """
        if run_id not in self._runs:
            raise RunNotFoundError(run_id)
        step_list = self._steps[run_id]
        step = Step(run_id=run_id, step_number=len(step_list) + 1)
        step_list.append(step)
        return step

    def get_steps(self, run_id: str) -> list[Step]:
        """Return all Steps for *run_id* in step-number order.

        Returns an empty list if the run exists but has no steps.

        Raises:
            RunNotFoundError: If *run_id* does not exist.
        """
        if run_id not in self._runs:
            raise RunNotFoundError(run_id)
        return list(self._steps[run_id])

    # ----------------------------------------------------------- housekeeping

    def clear(self) -> None:
        """Remove all stored runs and steps — useful for test isolation."""
        self._runs.clear()
        self._steps.clear()


# ---------------------------------------------------------------------------
# Application-level singleton
# ---------------------------------------------------------------------------

run_service = RunService()
