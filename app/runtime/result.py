"""RunResult — the typed return value of AgentEngine.run()."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from app.tasks.models import RunStatus


class RunResult(BaseModel):
    """Captures the outcome of a single agent Run.

    Returned by ``AgentEngine.run()`` regardless of whether the run
    succeeded or failed.  Callers can inspect ``status`` and branch on
    ``RunStatus.COMPLETED`` vs ``RunStatus.FAILED``.
    """

    task_id: str = Field(..., description="ID of the parent Task")
    run_id: str = Field(..., description="ID of the Run that was executed")
    status: RunStatus = Field(..., description="Terminal status of the Run")

    # Populated on success (FINISH action)
    result: Optional[str] = Field(
        default=None,
        description="Final answer returned by the FINISH action",
    )

    # Populated on failure
    error: Optional[str] = Field(
        default=None,
        description="Error message describing why the run failed",
    )

    # Execution statistics
    steps_executed: int = Field(
        default=0,
        ge=0,
        description="Number of Steps executed before the run terminated",
    )

    # M4 — populated only when a Run pauses awaiting a human decision.
    approval_request_id: Optional[str] = Field(
        default=None,
        description="ApprovalRequest id when the Run is WAITING_FOR_APPROVAL",
    )
