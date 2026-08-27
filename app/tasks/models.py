"""Domain models for Task, Run, and Step — the core execution hierarchy."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TaskStatus(str, Enum):
    """Lifecycle states of a Task."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RunStatus(str, Enum):
    """Lifecycle states of a Run (one execution attempt of a Task).

    M4 adds ``WAITING_FOR_APPROVAL``: the Run executed the model to select a
    side-effecting action, persisted that selection, and is now paused awaiting
    a human decision.  The Task remains ``RUNNING`` (the conceptual task is
    still in flight); only the execution attempt is paused.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING_FOR_APPROVAL = "waiting_for_approval"


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------


class Task(BaseModel):
    """Represents the user's conceptual goal.

    A Task is the top-level unit of work.  It may have multiple Runs
    (execution attempts), though M0B will introduce that lifecycle.
    """

    id: str = Field(default_factory=_new_id)
    goal: str = Field(..., description="Natural-language description of the goal")
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    model_config = {"frozen": False}

    def mark_running(self) -> None:
        self.status = TaskStatus.RUNNING
        self.updated_at = _now()

    def mark_completed(self) -> None:
        self.status = TaskStatus.COMPLETED
        self.updated_at = _now()

    def mark_failed(self) -> None:
        self.status = TaskStatus.FAILED
        self.updated_at = _now()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


class Run(BaseModel):
    """Represents one execution attempt of a Task.

    A single Task may eventually have multiple Runs (e.g. after a failure
    and retry).  Each Run owns a sequence of Steps.
    """

    id: str = Field(default_factory=_new_id)
    task_id: str = Field(..., description="ID of the parent Task")
    status: RunStatus = Field(default=RunStatus.PENDING)
    started_at: Optional[datetime] = Field(default=None)
    finished_at: Optional[datetime] = Field(default=None)
    # Populated when the run ends in a handled failure (AgentRuntimeError).
    error: Optional[str] = Field(default=None)

    # ---- M8 — routing decision (persisted so resume reuses the same model ----
    selected_provider: Optional[str] = Field(default=None)
    selected_model: Optional[str] = Field(default=None)
    routing_policy: Optional[str] = Field(default=None)
    routing_reason: Optional[str] = Field(default=None)
    routing_metadata: Optional[dict[str, Any]] = Field(default=None)

    model_config = {"frozen": False}

    def start(self) -> None:
        self.status = RunStatus.RUNNING
        self.started_at = _now()
        self.finished_at = None
        self.error = None

    def complete(self) -> None:
        self.status = RunStatus.COMPLETED
        self.finished_at = _now()

    def fail(self, error: Optional[str] = None) -> None:
        self.status = RunStatus.FAILED
        self.finished_at = _now()
        self.error = error

    def wait_for_approval(self) -> None:
        """Pause this Run pending a human approval decision (M4).

        The Task is left ``RUNNING`` (the conceptual task is still in flight);
        only the execution attempt is paused.  ``finished_at`` stays None.
        """
        self.status = RunStatus.WAITING_FOR_APPROVAL
        self.started_at = self.started_at or _now()
        self.finished_at = None
        self.error = None

    def resume_running(self) -> None:
        """Un-pause a previously WAITING_FOR_APPROVAL Run (M4)."""
        self.status = RunStatus.RUNNING
        self.finished_at = None


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


class Step(BaseModel):
    """Represents one reasoning / action iteration within a Run.

    Each Step captures a single model-call → action → tool-execution cycle.
    The fields below are the structural minimum for M0A.  Additional trace
    information (model_input, model_output, tool_result, latency_ms, …) is
    carried by the tracing layer rather than duplicated here.
    """

    id: str = Field(default_factory=_new_id)
    run_id: str = Field(..., description="ID of the parent Run")
    step_number: int = Field(..., ge=1, description="1-based step index within the Run")
    created_at: datetime = Field(default_factory=_now)
    # Reserved for future use — populated by the agent loop in M0B+
    finished_at: Optional[datetime] = Field(default=None)

    # ---- M2 durable execution state (enough to resume a Run) ----
    model_output: Optional[str] = Field(default=None)
    parsed_action: Optional[dict[str, Any]] = Field(default=None)
    tool_name: Optional[str] = Field(default=None)
    tool_arguments: Optional[dict[str, Any]] = Field(default=None)
    observation: Optional[str] = Field(default=None)
    tool_success: Optional[bool] = Field(default=None)
    tool_error: Optional[str] = Field(default=None)
    tool_error_code: Optional[str] = Field(default=None)


# ---------------------------------------------------------------------------
# API request / response helpers
# ---------------------------------------------------------------------------


class CreateTaskRequest(BaseModel):
    """Payload for POST /tasks."""

    goal: str = Field(..., min_length=1, description="The goal for Huginn to pursue")


class TaskResponse(BaseModel):
    """Public representation of a Task returned by the API."""

    id: str
    goal: str
    status: TaskStatus
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_task(cls, task: Task) -> "TaskResponse":
        return cls(
            id=task.id,
            goal=task.goal,
            status=task.status,
            created_at=task.created_at,
            updated_at=task.updated_at,
        )
