"""Approval domain models (M4).

Concepts:

* ``PolicyOutcome``  — what the *approval policy* decides about a tool call:
  ALLOW / DENY / ASK.  (The policy may be LLM-free and deterministic.)
* ``ApprovalStatus`` — lifecycle of an ``ApprovalRequest``: PENDING → APPROVED
  or DENIED.  (The human/system decision.)
* ``ApprovalPolicyResult`` — the typed result returned by an ``ApprovalPolicy``.
* ``ApprovalContext`` — read-only info handed to a policy when evaluating.
* ``ApprovalRequest`` — a persisted pending human decision bound to an exact
  action (run_id + step_number + tool_name + tool_arguments).
"""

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


class PolicyOutcome(str, Enum):
    """Outcome of evaluating a tool call against the approval policy."""

    ALLOW = "allow"   # tool may execute immediately
    DENY = "deny"     # tool must not execute; model gets a denial observation
    ASK = "ask"       # tool must not execute; persist approval request, pause Run


class ApprovalStatus(str, Enum):
    """Decision lifecycle for a persisted ApprovalRequest."""

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


class ApprovalPolicyResult(BaseModel):
    """Typed result of :meth:`ApprovalPolicy.evaluate`."""

    outcome: PolicyOutcome = Field(..., description="allow | deny | ask")
    reason: str = Field(..., description="Human-readable rationale")
    tool_name: str = Field(..., description="Tool the policy evaluated")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Exact arguments evaluated")
    policy_name: str = Field(default="unknown", description="Which policy produced this result")
    risk_level: str = Field(default="low")
    tool_description: Optional[str] = Field(default=None)


class ApprovalContext(BaseModel):
    """Read-only context supplied to an approval policy."""

    task_id: str
    run_id: str
    step_number: int
    goal: str


class ApprovalRequest(BaseModel):
    """A persisted human-decision request bound to one exact tool action."""

    id: str = Field(default_factory=_new_id)
    task_id: str
    run_id: str
    step_number: int
    tool_name: str
    tool_arguments: dict[str, Any]
    reason: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    decision: Optional[ApprovalStatus] = None
    decision_reason: Optional[str] = None
    policy_name: Optional[str] = None
    risk_level: Optional[str] = None
    tool_description: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_now)
    decided_at: Optional[datetime] = None

    @property
    def is_terminal(self) -> bool:
        return self.status in (ApprovalStatus.APPROVED, ApprovalStatus.DENIED)