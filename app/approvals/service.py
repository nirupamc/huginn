"""Approval repository + service (M4).

The engine depends on :class:`ApprovalService`, which delegates to a
repository.  Default constructor uses an in-memory repository (fast tests);
a SQLite-backed repository is wired in the durable app context.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.approvals.errors import ApprovalNotFoundError, AlreadyDecidedError
from app.approvals.models import (
    ApprovalContext,
    ApprovalPolicyResult,
    ApprovalRequest,
    ApprovalStatus,
    PolicyOutcome,
)

logger = logging.getLogger("huginn.approvals")


# Re-export the policy types for callers that build policies.
__all__ = [
    "ApprovalContext",
    "ApprovalPolicyResult",
    "ApprovalRequest",
    "ApprovalStatus",
    "PolicyOutcome",
    "ApprovalRepository",
    "InMemoryApprovalRepository",
    "ApprovalService",
    "AllowAllApprovalPolicy",
    "MetadataApprovalPolicy",
]


class ApprovalRepository:
    """Append-only-ish repository for ApprovalRequest aggregates."""

    def create(self, request: "ApprovalRequest") -> "ApprovalRequest": ...
    def get(self, approval_id: str) -> "ApprovalRequest": ...
    def save_decision(
        self,
        approval_id: str,
        status: ApprovalStatus,
        decided_by: str,
        reason: str,
    ) -> "ApprovalRequest": ...
    def get_pending_for_run(self, run_id: str) -> Optional["ApprovalRequest"]: ...
    def list_by_run(self, run_id: str) -> list["ApprovalRequest"]: ...
    def clear(self) -> None: ...


class InMemoryApprovalRepository:
    def __init__(self) -> None:
        self._by_id: dict[str, ApprovalRequest] = {}
        self._by_run: dict[str, list[ApprovalRequest]] = {}

    def create(self, request: ApprovalRequest) -> ApprovalRequest:
        request = ApprovalRequest.model_validate(request.model_dump())
        self._by_id[request.id] = request
        self._by_run.setdefault(request.run_id, []).append(request)
        return request

    def get(self, approval_id: str) -> ApprovalRequest:
        if approval_id not in self._by_id:
            raise ApprovalNotFoundError(approval_id)
        return self._by_id[approval_id]

    def save_decision(
        self,
        approval_id: str,
        status: ApprovalStatus,
        decided_by: str,
        reason: str,
    ) -> ApprovalRequest:
        request = self._by_id[approval_id]
        if request.status != ApprovalStatus.PENDING:
            raise AlreadyDecidedError(approval_id, request.status.value)
        request.status = status
        request.decision = status
        request.decision_reason = f"{decided_by}: {reason}" if reason else decided_by
        request.decided_at = _now()
        return request

    def get_pending_for_run(self, run_id: str) -> Optional[ApprovalRequest]:
        for r in self._by_run.get(run_id, []):
            if r.status == ApprovalStatus.PENDING:
                return r
        return None

    def list_by_run(self, run_id: str) -> list[ApprovalRequest]:
        return list(self._by_run.get(run_id, []))

    def clear(self) -> None:
        self._by_id.clear()
        self._by_run.clear()


def _now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)


class ApprovalService:
    """Persist and resolve approval requests for a Run."""

    def __init__(self, repository: Optional["object"] = None) -> None:
        if repository is None:
            repository = InMemoryApprovalRepository()
        self._repo = repository

    def create(self, request: ApprovalRequest) -> ApprovalRequest:
        return self._repo.create(request)

    def get(self, approval_id: str) -> ApprovalRequest:
        try:
            return self._repo.get(approval_id)
        except KeyError as exc:
            raise ApprovalNotFoundError(approval_id) from exc

    def save_decision(
        self,
        approval_id: str,
        status: ApprovalStatus,
        decided_by: str,
        reason: str = "",
    ) -> ApprovalRequest:
        saved = self._repo.save_decision(approval_id, status, decided_by, reason)
        logger.info(
            "Approval decision  approval_id=%s  run_id=%s  tool=%s  decision=%s  decided_by=%s",
            saved.id, saved.run_id, saved.tool_name, status.value, decided_by,
        )
        return saved

    def get_pending_for_run(self, run_id: str) -> Optional[ApprovalRequest]:
        return self._repo.get_pending_for_run(run_id)

    def list_by_run(self, run_id: str) -> list[ApprovalRequest]:
        return self._repo.list_by_run(run_id)

    def clear(self) -> None:
        if hasattr(self._repo, "clear"):
            self._repo.clear()


# Lazy re-exports so callers can import policies from the service module too.
from app.approvals.policy import AllowAllApprovalPolicy, MetadataApprovalPolicy  # noqa: E402
