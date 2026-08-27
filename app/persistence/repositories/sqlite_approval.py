"""SQLite-backed approval repository (M4)."""

from __future__ import annotations

from typing import Optional

from app.approvals.models import ApprovalRequest, ApprovalStatus
from app.persistence.models import ApprovalRequestORM


class SqliteApprovalRepository:
    def __init__(self, database) -> None:
        self._db = database

    def _to_orm(self, request: ApprovalRequest) -> ApprovalRequestORM:
        return ApprovalRequestORM(
            id=request.id,
            task_id=request.task_id,
            run_id=request.run_id,
            step_number=request.step_number,
            tool_name=request.tool_name,
            tool_arguments=request.tool_arguments,
            reason=request.reason,
            status=request.status.value,
            decision=request.decision.value if request.decision else None,
            decision_reason=request.decision_reason,
            policy_name=request.policy_name,
            risk_level=request.risk_level,
            tool_description=request.tool_description,
            metadata_json=request.metadata or None,
            created_at=request.created_at,
            decided_at=request.decided_at,
        )

    def _from_orm(self, orm: ApprovalRequestORM) -> ApprovalRequest:
        return ApprovalRequest(
            id=orm.id,
            task_id=orm.task_id,
            run_id=orm.run_id,
            step_number=orm.step_number,
            tool_name=orm.tool_name,
            tool_arguments=orm.tool_arguments,
            reason=orm.reason,
            status=ApprovalStatus(orm.status),
            decision=ApprovalStatus(orm.decision) if orm.decision else None,
            decision_reason=orm.decision_reason,
            policy_name=orm.policy_name,
            risk_level=orm.risk_level,
            tool_description=orm.tool_description,
            metadata=orm.metadata_json if orm.metadata_json is not None else {},
            created_at=orm.created_at,
            decided_at=orm.decided_at,
        )

    def create(self, request: ApprovalRequest) -> ApprovalRequest:
        with self._db.Session() as session:
            session.add(self._to_orm(request))
            session.commit()
        return request

    def get(self, approval_id: str) -> ApprovalRequest:
        from app.approvals.errors import ApprovalNotFoundError

        with self._db.Session() as session:
            orm = session.get(ApprovalRequestORM, approval_id)
            if orm is None:
                raise ApprovalNotFoundError(approval_id)
            return self._from_orm(orm)

    def save_decision(
        self,
        approval_id: str,
        status: ApprovalStatus,
        decided_by: str,
        reason: str,
    ) -> ApprovalRequest:
        from app.approvals.errors import ApprovalNotFoundError

        with self._db.Session() as session:
            orm = session.get(ApprovalRequestORM, approval_id)
            if orm is None:
                raise ApprovalNotFoundError(approval_id)
            if orm.status not in ("pending",):
                from app.approvals.errors import AlreadyDecidedError

                raise AlreadyDecidedError(approval_id, orm.status)
            orm.status = status.value
            orm.decision = status.value
            orm.decision_reason = f"{decided_by}: {reason}" if reason else decided_by
            orm.decided_at = _now()
            session.commit()
            session.refresh(orm)
            return self._from_orm(orm)

    def get_pending_for_run(self, run_id: str) -> Optional[ApprovalRequest]:
        with self._db.Session() as session:
            orm = (
                session.query(ApprovalRequestORM)
                .filter(
                    ApprovalRequestORM.run_id == run_id,
                    ApprovalRequestORM.status == ApprovalStatus.PENDING.value,
                )
                .order_by(ApprovalRequestORM.created_at)
                .first()
            )
            return self._from_orm(orm) if orm else None

    def list_by_run(self, run_id: str) -> list[ApprovalRequest]:
        with self._db.Session() as session:
            orms = (
                session.query(ApprovalRequestORM)
                .filter(ApprovalRequestORM.run_id == run_id)
                .order_by(ApprovalRequestORM.created_at)
                .all()
            )
            return [self._from_orm(o) for o in orms]

    def clear(self) -> None:
        pass


def _now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)
