"""M4 approval exceptions."""

from __future__ import annotations


class ApprovalError(Exception):
    """Base for approval-related errors."""


class ApprovalNotFoundError(ApprovalError):
    """The requested approval request does not exist."""

    def __init__(self, approval_id: str) -> None:
        super().__init__(f"ApprovalRequest not found: {approval_id}")
        self.approval_id = approval_id


class ApprovalRequiredError(ApprovalError):
    """A Run is paused awaiting an approval decision; plain resume is refused."""

    def __init__(self, run_id: str, approval_id: str | None = None) -> None:
        msg = f"Run {run_id} is waiting for approval"
        if approval_id:
            msg += f": {approval_id}"
        super().__init__(msg)
        self.run_id = run_id
        self.approval_id = approval_id


class AlreadyDecidedError(ApprovalError):
    """A terminal decision has already been recorded for an approval request."""

    def __init__(self, approval_id: str, status: str) -> None:
        super().__init__(
            f"ApprovalRequest {approval_id} is already {status} and cannot be changed"
        )
        self.approval_id = approval_id
        self.status = status


class RunNotWaitingForApprovalError(ApprovalError):
    """The approval's Run is not currently paused in WAITING_FOR_APPROVAL."""

    def __init__(self, run_id: str, status: str) -> None:
        super().__init__(
            f"Run {run_id} is not waiting for approval (status={status})"
        )
        self.run_id = run_id
        self.status = status
