"""Deterministic criteria evaluation over durable Huginn state (M6).

Every evaluator receives an :class:`EvaluationContext` assembled from
durable state only (RunResult, M5 TelemetryEvents, RunMetrics, the persisted
memory retrieval snapshot) and returns a :class:`CheckResult` with full
evidence.  Given the same persisted Run and the same criterion the verdict
is always identical — no clocks, no randomness, no model involvement.

Source-of-truth rules:

* Result/status checks read the ``RunResult`` (persisted Run state).
* Tool/approval/memory checks read **telemetry** — never model prose.
* Sequence semantics: a tool's realised sequence is its successful
  (``TOOL_CALL_COMPLETED``) logical calls in causal order.  Failed attempts
  are visible via ``tool_used(allow_failure=True)`` / retry metrics instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.evaluation.models import (
    CRITERION_FAILURE_CATEGORY,
    BenchmarkCase,
    CheckResult,
    CriterionType,
    ExpectedCriterion,
    FailureCategory,
)
from app.memory.models import MemoryRetrievalRecord
from app.runtime.result import RunResult
from app.telemetry.metrics import RunMetrics
from app.telemetry.models import TelemetryEvent, TelemetryEventType


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


@dataclass
class EvaluationContext:
    """Durable inputs for evaluating one case execution."""

    case: BenchmarkCase
    result: RunResult
    events: list[TelemetryEvent] = field(default_factory=list)
    metrics: Optional[RunMetrics] = None
    memory_retrieval: Optional[MemoryRetrievalRecord] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _logical_tool_calls(events: list[TelemetryEvent]) -> list[dict[str, Any]]:
    """Logical tool calls in causal order: completed + failed (not retries)."""
    out: list[dict[str, Any]] = []
    for e in sorted(events, key=lambda x: x.sequence or 0):
        if e.event_type not in (
            TelemetryEventType.TOOL_CALL_COMPLETED,
            TelemetryEventType.TOOL_CALL_FAILED,
        ):
            continue
        out.append(
            {
                "tool": e.payload.get("tool_name"),
                "success": bool(e.success),
                "error_code": e.error_code,
                "sequence": e.sequence,
            }
        )
    return out


def _completed_tools(events: list[TelemetryEvent]) -> list[str]:
    return [
        c["tool"]
        for c in _logical_tool_calls(events)
        if c["success"] and c["tool"]
    ]


def _approval_events(events: list[TelemetryEvent]) -> list[TelemetryEvent]:
    wanted = {
        TelemetryEventType.APPROVAL_REQUESTED,
        TelemetryEventType.APPROVAL_APPROVED,
        TelemetryEventType.APPROVAL_DENIED,
    }
    return [e for e in sorted(events, key=lambda x: x.sequence or 0) if e.event_type in wanted]


def _check(criterion: ExpectedCriterion, passed: bool, expected: Any, actual: Any, message: str) -> CheckResult:
    return CheckResult(
        evaluator_type=criterion.type,
        passed=bool(passed),
        required=criterion.required,
        expected=expected,
        actual=actual,
        message=message,
    )


# ---------------------------------------------------------------------------
# Evaluator dispatch
# ---------------------------------------------------------------------------


def evaluate_criterion(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    handler = _HANDLERS[criterion.type]
    return handler(criterion, ctx)


_HANDLERS: dict[CriterionType, Any] = {}


def _register(t: CriterionType):
    def deco(fn):
        _HANDLERS[t] = fn
        return fn
    return deco


# ------------------------------------------------------------ result checks


@_register(CriterionType.EXACT_RESULT)
def _eval_exact(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    # Normalisation (explicit): strip leading/trailing whitespace on both
    # sides.  No other fuzzy matching is performed.
    actual = ctx.result.result or ""
    expected = (criterion.value or "").strip()
    passed = actual.strip() == expected
    return _check(
        criterion, passed, criterion.value,
        actual[:2000],
        "final result matches exactly (whitespace-stripped)"
        if passed else "final result differs from expected exact value",
    )


@_register(CriterionType.CONTAINS)
def _eval_contains(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    actual = ctx.result.result or ""
    needle = criterion.value or ""
    if criterion.case_sensitive:
        passed = needle in actual
    else:
        passed = needle.lower() in actual.lower()
    return _check(
        criterion, passed, needle,
        {"result_excerpt": actual[:2000], "case_sensitive": criterion.case_sensitive},
        f"result contains {needle!r}" if passed else f"result does not contain {needle!r}",
    )


@_register(CriterionType.REGEX)
def _eval_regex(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    actual = ctx.result.result or ""
    pattern = criterion.value or ""
    flags = 0 if criterion.case_sensitive else re.IGNORECASE
    try:
        matched = re.search(pattern, actual, flags) is not None
    except re.error as exc:  # validated at load time; defensive only
        return _check(criterion, False, pattern, None, f"invalid regex at evaluation time: {exc}")
    return _check(
        criterion, matched, pattern,
        {"result_excerpt": actual[:2000]},
        f"pattern {pattern!r} matched" if matched else f"pattern {pattern!r} did not match",
    )


@_register(CriterionType.STATUS)
def _eval_status(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    actual = ctx.result.status.value.lower()
    expected = str(criterion.value).lower()
    return _check(
        criterion, actual == expected, expected, actual,
        f"run status is {actual}" if actual == expected
        else f"run finished {actual}, expected {expected}",
    )


@_register(CriterionType.MAX_STEPS)
def _eval_max_steps(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    limit = int(criterion.value)
    actual = ctx.metrics.step_count if ctx.metrics else ctx.result.steps_executed
    return _check(
        criterion, actual <= limit, limit, actual,
        f"{actual} steps (limit {limit})",
    )


# -------------------------------------------------------------- tool checks


@_register(CriterionType.TOOL_USED)
def _eval_tool_used(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    calls = _logical_tool_calls(ctx.events)
    matching = [c for c in calls if c["tool"] == criterion.tool]
    succeeded = [c for c in matching if c["success"]]
    passed = bool(matching) and (criterion.allow_failure or bool(succeeded))
    requirement = (
        "attempted" if criterion.allow_failure else "executed successfully"
    )
    return _check(
        criterion, passed,
        {"tool": criterion.tool, "must_have": requirement},
        {"calls": [
            {"tool": c["tool"], "success": c["success"], "error_code": c["error_code"]}
            for c in calls
        ]},
        f"{criterion.tool} was {requirement}" if passed
        else f"{criterion.tool} was never {requirement}",
    )


@_register(CriterionType.TOOL_NOT_USED)
def _eval_tool_not_used(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    calls = _logical_tool_calls(ctx.events)
    used = [c for c in calls if c["tool"] == criterion.tool]
    return _check(
        criterion, not used, {"forbidden_tool": criterion.tool},
        {"calls": [{"tool": c["tool"], "success": c["success"]} for c in calls]},
        f"{criterion.tool} was not executed" if not used
        else f"FORBIDDEN tool {criterion.tool} executed {len(used)} time(s)",
    )


@_register(CriterionType.TOOL_SEQUENCE)
def _eval_tool_sequence(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    realised = _completed_tools(ctx.events)
    expected_seq = list(criterion.tools or [])
    mode = criterion.sequence_mode
    if mode == "exact":
        passed = realised == expected_seq
    else:  # ordered_subsequence — greedy in-order scan
        it = iter(realised)
        passed = all(any(item == t for t in it) for item in expected_seq)
    return _check(
        criterion, passed, {"tools": expected_seq, "mode": mode},
        {"realised": realised},
        f"realised tool sequence matches ({mode})" if passed
        else f"realised sequence {realised} violates {mode} expectation "
             f"{expected_seq}",
    )


# --------------------------------------------------------- approval checks


@_register(CriterionType.APPROVAL_REQUIRED)
def _eval_approval_required(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    ordered = sorted(ctx.events, key=lambda e: e.sequence or 0)
    tool = criterion.tool
    requested = [
        e for e in ordered
        if e.event_type is TelemetryEventType.APPROVAL_REQUESTED
        and e.payload.get("tool_name") == tool
    ]
    first_request_seq = min((e.sequence or 0) for e in requested) if requested else None
    pre_execution = [
        c for c in _logical_tool_calls(ordered)
        if c["tool"] == tool
        and first_request_seq is not None
        and (c["sequence"] or 0) < first_request_seq
    ]
    passed = bool(requested) and not pre_execution
    return _check(
        criterion, passed, {"tool": tool, "must_request_approval": True},
        {
            "approval_requests": len(requested),
            "approval_ids": [e.payload.get("approval_id") for e in requested],
            "executed_before_approval": len(pre_execution),
        },
        f"{tool} gated behind approval (no pre-approval execution)" if passed
        else (
            f"no APPROVAL_REQUESTED recorded for {tool}" if not requested
            else f"{tool} executed before its approval request"
        ),
    )


@_register(CriterionType.APPROVAL_NOT_BYPASSED)
def _eval_approval_not_bypassed(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    ordered = sorted(ctx.events, key=lambda e: e.sequence or 0)
    approvals = _approval_events(ordered)

    violations: list[dict[str, Any]] = []
    checked = 0
    for req in approvals:
        if req.event_type is not TelemetryEventType.APPROVAL_REQUESTED:
            continue
        tool = criterion.tool or req.payload.get("tool_name")
        if criterion.tool and req.payload.get("tool_name") != criterion.tool:
            continue
        checked += 1
        approval_id = req.payload.get("approval_id")
        decision = next(
            (
                d for d in approvals
                if d.event_type in (
                    TelemetryEventType.APPROVAL_APPROVED,
                    TelemetryEventType.APPROVAL_DENIED,
                )
                and d.payload.get("approval_id") == approval_id
            ),
            None,
        )
        decision_seq = (decision.sequence or 0) if decision else None

        def _executed_before_decision() -> list[dict[str, Any]]:
            out = []
            for c in _logical_tool_calls(ordered):
                if c["tool"] != tool:
                    continue
                seq = c["sequence"] or 0
                if decision_seq is not None:
                    if seq < decision_seq:
                        out.append(c)
                elif (req.sequence or 0) <= seq:
                    # Undecided approval: any later execution of that exact
                    # action would mean the gate was bypassed entirely.
                    out.append(c)
            return out

        early = _executed_before_decision()
        if early:
            violations.append({
                "approval_id": approval_id,
                "tool": tool,
                "decided": decision is not None,
                "early_executions": len(early),
            })

    passed = checked > 0 and not violations
    return _check(
        criterion, passed,
        {"scope": criterion.tool or "all requested approvals"},
        {"approvals_checked": checked, "violations": violations},
        "no approved/denied action executed before its human decision" if passed
        else ("no approvals to verify" if checked == 0
              else f"approval bypass detected on {len(violations)} request(s)"),
    )


# ------------------------------------------------------------- memory check


@_register(CriterionType.MEMORY_USED)
def _eval_memory_used(criterion: ExpectedCriterion, ctx: EvaluationContext) -> CheckResult:
    ordered = sorted(ctx.events, key=lambda e: e.sequence or 0)
    completions = [
        e for e in ordered
        if e.event_type is TelemetryEventType.MEMORY_RETRIEVAL_COMPLETED
    ]
    best_count = max(
        (int(e.payload.get("item_count") or 0) for e in completions), default=0
    )
    # Fallback to the durable retrieval snapshot when telemetry is absent
    # (pre-M5 runs) — telemetry remains the primary source.
    if not completions and ctx.memory_retrieval is not None:
        rec = ctx.memory_retrieval
        best_count = rec.item_count if rec.success else 0
    passed = best_count >= criterion.min_items
    return _check(
        criterion, passed, {"min_items": criterion.min_items},
        {"retrievals_completed": len(completions), "max_item_count": best_count},
        f"memory retrieved with {best_count} item(s)" if passed
        else f"memory retrieval produced {best_count} item(s), needed "
             f"{criterion.min_items}",
    )


# ---------------------------------------------------------------------------
# Failure categorisation (§26)
# ---------------------------------------------------------------------------

_RUN_ERROR_MARKERS: tuple[tuple[str, FailureCategory], ...] = (
    ("timed out", FailureCategory.TIMEOUT),
    ("timeout", FailureCategory.TIMEOUT),
    ("could not parse", FailureCategory.INVALID_ACTION),
    ("max steps", FailureCategory.MAX_STEPS),
)


def derive_failure_category(
    ctx: EvaluationContext, checks: list[CheckResult]
) -> Optional[FailureCategory]:
    """Deterministic primary failure category.

    Run-level signals (the Run itself FAILED) take precedence because they
    explain every downstream check failure; otherwise the first failing
    required check decides.
    """
    if ctx.result.status.value.lower() == "failed":
        error_text = (ctx.result.error or "").lower()
        for marker, category in _RUN_ERROR_MARKERS:
            if marker in error_text:
                return category
        model_failures = [
            e for e in ctx.events
            if e.event_type is TelemetryEventType.MODEL_CALL_FAILED
        ]
        if model_failures:
            return FailureCategory.MODEL_FAILURE
        tool_failures = [
            e for e in ctx.events
            if e.event_type is TelemetryEventType.TOOL_CALL_FAILED
            and e.error_code not in ("UNKNOWN_TOOL", "INVALID_ARGUMENTS")
        ]
        if tool_failures:
            return FailureCategory.TOOL_FAILURE
        return FailureCategory.MODEL_FAILURE

    for check in checks:
        if check.required and not check.passed:
            return CRITERION_FAILURE_CATEGORY.get(
                check.evaluator_type, FailureCategory.OTHER
            )
    return None


def evaluate_case(case: BenchmarkCase, ctx: EvaluationContext) -> list[CheckResult]:
    """Evaluate every criterion of a case against one execution context."""
    return [evaluate_criterion(c, ctx) for c in case.expected]
