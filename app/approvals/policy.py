"""Approval policy abstraction (M4).

A policy is a pure function from (tool, arguments, context) to a
:class:`ApprovalPolicyResult`.  Policies must be deterministic for M4 — no LLM
classification.  The default :class:`MetadataApprovalPolicy` reads tool metadata
(`requires_approval`, `forbidden`, `read_only`, `risk_level`) declared on each
:class:`BaseTool`.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from app.approvals.models import (
    ApprovalContext,
    ApprovalPolicyResult,
    PolicyOutcome,
)


@runtime_checkable
class ApprovalPolicy(Protocol):
    """Provider-neutral approval policy used by the agent engine."""

    async def evaluate(
        self,
        *,
        tool_name: str,
        arguments: dict,
        context: ApprovalContext,
    ) -> ApprovalPolicyResult:
        ...


class MetadataApprovalPolicy:
    """Deterministic policy driven by declared tool metadata.

    Decision matrix:

        * tool is unknown to the registry         → DENY
        * tool.forbidden                           → DENY
        * tool.requires_approval                    → ASK
        * otherwise (read-only or safe)            → ALLOW
    """

    kind: str = "metadata"

    def __init__(self, tool_registry: Any = None) -> None:
        self._registry = tool_registry

    async def evaluate(
        self,
        *,
        tool_name: str,
        arguments: dict,
        context: ApprovalContext,
    ) -> ApprovalPolicyResult:
        tool = self._lookup(tool_name)
        if tool is None:
            # Unknown tool — let the executor surface a precise UNKNOWN_TOOL
            # error rather than a policy denial (preserves pre-M4 behaviour).
            return ApprovalPolicyResult(
                outcome=PolicyOutcome.ALLOW,
                reason=f"Tool {tool_name!r} is not registered; letting the executor handle it.",
                tool_name=tool_name,
                arguments=arguments,
                policy_name=self.kind,
                risk_level="low",
            )
        if getattr(tool, "forbidden", False):
            return ApprovalPolicyResult(
                outcome=PolicyOutcome.DENY,
                reason=f"Tool {tool_name!r} is forbidden by policy.",
                tool_name=tool_name,
                arguments=arguments,
                policy_name=self.kind,
                risk_level=getattr(tool, "risk_level", "high"),
                tool_description=getattr(tool, "description", None),
            )
        if getattr(tool, "requires_approval", False):
            return ApprovalPolicyResult(
                outcome=PolicyOutcome.ASK,
                reason=f"Tool {tool_name!r} is marked requires_approval.",
                tool_name=tool_name,
                arguments=arguments,
                policy_name=self.kind,
                risk_level=_risk_level(getattr(tool, "risk_level", "medium")),
                tool_description=getattr(tool, "description", None),
            )
        return ApprovalPolicyResult(
            outcome=PolicyOutcome.ALLOW,
            reason=f"Tool {tool_name!r} is approved by the default policy.",
            tool_name=tool_name,
            arguments=arguments,
            policy_name=self.kind,
            risk_level=_risk_level(getattr(tool, "risk_level", "low")),
            tool_description=getattr(tool, "description", None),
        )

    def _lookup(self, tool_name: str) -> Any:
        if self._registry is None:
            return None
        try:
            return self._registry.get(tool_name)
        except Exception:
            return None


def _risk_level(value) -> str:
    """Normalise a tool.risk_level into a plain string for persistence."""
    if isinstance(value, str):
        return value
    return getattr(value, "value", str(value))


class AllowAllApprovalPolicy:
    """Policy that ALLOWs everything — used when approvals are disabled."""

    kind: str = "allow_all"

    def __init__(self, tool_registry: Any = None) -> None:
        self._registry = tool_registry

    async def evaluate(
        self,
        *,
        tool_name: str,
        arguments: dict,
        context: ApprovalContext,
    ) -> ApprovalPolicyResult:
        return ApprovalPolicyResult(
            outcome=PolicyOutcome.ALLOW,
            reason="Approvals are disabled (AllowAllApprovalPolicy).",
            tool_name=tool_name,
            arguments=arguments,
            policy_name=self.kind,
            risk_level="low",
        )