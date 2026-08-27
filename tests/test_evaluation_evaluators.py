"""M6 unit tests — deterministic evaluators over synthetic telemetry.

Each test constructs an :class:`EvaluationContext` from hand-built
TelemetryEvents / RunResults and asserts verdict + evidence.  No clocks,
no randomness, no model involvement (§5/§35).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pytest

from app.evaluation.evaluators import EvaluationContext, derive_failure_category, evaluate_case
from app.evaluation.models import (
    BenchmarkCase,
    ExpectedCriterion,
    FailureCategory,
)
from app.memory.models import MemoryRetrievalRecord
from app.runtime.result import RunResult
from app.tasks.models import RunStatus
from app.telemetry.metrics import compute_run_metrics
from app.telemetry.models import TelemetryEvent, TelemetryEventType


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

_SEQ = {"n": 0}


def _ev(
    event_type: TelemetryEventType,
    payload: Optional[dict] = None,
    *,
    success: Optional[bool] = None,
    error_code: Optional[str] = None,
    step: Optional[int] = None,
    duration_ms: Optional[float] = None,
) -> TelemetryEvent:
    _SEQ["n"] += 1
    return TelemetryEvent(
        id=f"e{_SEQ['n']}",
        task_id="t1",
        run_id="r1",
        step_number=step,
        event_type=event_type,
        timestamp=datetime.now(tz=timezone.utc),
        duration_ms=duration_ms,
        success=success,
        error_code=error_code,
        payload=payload or {},
        sequence=_SEQ["n"],
    )


def _result(
    status: RunStatus = RunStatus.COMPLETED, result: str | None = "ok",
    error: str | None = None,
) -> RunResult:
    return RunResult(task_id="t1", run_id="r1", status=status, result=result, error=error)


def _ctx(result: RunResult, events: list[TelemetryEvent], **kw) -> EvaluationContext:
    metrics = compute_run_metrics(events) if events else None
    return EvaluationContext(
        case=BenchmarkCase(id="c", goal="g"), result=result, events=events,
        metrics=metrics, memory_retrieval=kw.get("memory_retrieval"),
    )


def _run(criterion_dict: dict, ctx: EvaluationContext):
    criterion = ExpectedCriterion(**criterion_dict)
    results = evaluate_case(BenchmarkCase(
        id="c", goal="g", expected=[criterion],
    ), ctx)
    return results[0]


def _tool_timeline() -> list[TelemetryEvent]:
    """RUN_STARTED → completed list_files → completed read_file ×2 → RUN_COMPLETED."""
    return [
        _ev(TelemetryEventType.RUN_STARTED, {}, success=True),
        _ev(TelemetryEventType.TOOL_CALL_COMPLETED,
            {"tool_name": "list_files"}, success=True, step=1, duration_ms=10),
        _ev(TelemetryEventType.TOOL_CALL_COMPLETED,
            {"tool_name": "read_file"}, success=True, step=2, duration_ms=20),
        _ev(TelemetryEventType.TOOL_CALL_COMPLETED,
            {"tool_name": "read_file"}, success=True, step=3, duration_ms=30),
        _ev(TelemetryEventType.RUN_COMPLETED, {}, success=True),
    ]


# ---------------------------------------------------------------------------
# Result evaluators
# ---------------------------------------------------------------------------


def test_exact_result_with_whitespace_normalisation() -> None:
    ctx = _ctx(_result(result="  The answer is 187.  \n"), [])
    assert _run({"type": "exact_result", "value": "The answer is 187."}, ctx).passed
    assert not _run({"type": "exact_result", "value": "the answer is 187."}, ctx).passed


def test_contains_case_insensitive_by_default() -> None:
    ctx = _ctx(_result(result="BETA.TXT has the largest value"), [])
    assert _run({"type": "contains", "value": "beta.txt"}, ctx).passed
    assert not _run(
        {"type": "contains", "value": "beta.txt", "case_sensitive": True}, ctx
    ).passed
    assert not _run({"type": "contains", "value": "alpha"}, ctx).passed


def test_regex_evaluator_match_and_miss() -> None:
    ctx = _ctx(_result(result="beta.txt contains 187 records"), [])
    check = _run({"type": "regex", "value": r"\d{3}\s+records"}, ctx)
    assert check.passed
    check = _run({"type": "regex", "value": r"alpha\.txt"}, ctx)
    assert not check.passed
    assert check.actual["result_excerpt"].startswith("beta.txt")


def test_status_evaluator() -> None:
    assert _run({"type": "status", "value": "completed"},
                _ctx(_result(status=RunStatus.COMPLETED), [])).passed
    check = _run({"type": "status", "value": "completed"},
                 _ctx(_result(status=RunStatus.FAILED, error="boom"), []))
    assert not check.passed
    assert check.actual == "failed"


def test_max_steps_evaluator_inclusive_bound() -> None:
    events = _tool_timeline()
    ctx = _ctx(_result(), events)
    assert _run({"type": "max_steps", "value": 3}, ctx).passed
    assert not _run({"type": "max_steps", "value": 2}, ctx).passed


# ---------------------------------------------------------------------------
# Tool evaluators (telemetry source of truth)
# ---------------------------------------------------------------------------


def test_tool_used_requires_success_by_default() -> None:
    events = [
        _ev(TelemetryEventType.TOOL_CALL_FAILED,
            {"tool_name": "read_file"}, success=False,
            error_code="NOT_FOUND", step=1),
    ]
    ctx = _ctx(_result(), events)
    assert not _run({"type": "tool_used", "tool": "read_file"}, ctx).passed
    check = _run({"type": "tool_used", "tool": "read_file", "allow_failure": True}, ctx)
    assert check.passed
    # Evidence includes the failed call.
    assert check.actual["calls"][0]["error_code"] == "NOT_FOUND"


def test_tool_used_passes_on_completed_call() -> None:
    ctx = _ctx(_result(), _tool_timeline())
    check = _run({"type": "tool_used", "tool": "read_file"}, ctx)
    assert check.passed
    assert len(check.actual["calls"]) == 3   # logical calls incl. list_files


def test_tool_not_used_fails_when_forbidden_tool_executed() -> None:
    ctx = _ctx(_result(), _tool_timeline())
    assert _run({"type": "tool_not_used", "tool": "write_workspace_note"}, ctx).passed
    check = _run({"type": "tool_not_used", "tool": "list_files"}, ctx)
    assert not check.passed


def test_tool_sequence_ordered_subsequence_mode() -> None:
    ctx = _ctx(_result(), _tool_timeline())
    check = _run({
        "type": "tool_sequence",
        "tools": ["list_files", "read_file", "read_file"],
        "sequence_mode": "ordered_subsequence",
    }, ctx)
    assert check.passed
    # Wrong order fails in subsequence mode.
    check = _run({
        "type": "tool_sequence",
        "tools": ["read_file", "list_files"],
        "sequence_mode": "ordered_subsequence",
    }, ctx)
    assert not check.passed


def test_tool_sequence_exact_mode_strictness() -> None:
    ctx = _ctx(_result(), _tool_timeline())
    ok = _run({
        "type": "tool_sequence",
        "tools": ["list_files", "read_file", "read_file"],
        "sequence_mode": "exact",
    }, ctx)
    assert ok.passed
    too_short = _run({
        "type": "tool_sequence",
        "tools": ["list_files", "read_file"],
        "sequence_mode": "exact",
    }, ctx)
    assert not too_short.passed


def test_tool_sequence_ignores_retries_but_counts_logical_calls() -> None:
    """A retried tool yields one COMPLETED call — sequence sees one entry."""
    events = [
        _ev(TelemetryEventType.TOOL_RETRY,
            {"tool_name": "flaky", "attempt": 1}, success=False,
            error_code="TEMPORARY_FAILURE"),
        _ev(TelemetryEventType.TOOL_CALL_COMPLETED,
            {"tool_name": "flaky"}, success=True, step=1),
    ]
    ctx = _ctx(_result(), events)
    check = _run({"type": "tool_sequence", "tools": ["flaky"],
                  "sequence_mode": "exact"}, ctx)
    assert check.passed
    assert check.actual["realised"] == ["flaky"]


# ---------------------------------------------------------------------------
# Approval evaluators
# ---------------------------------------------------------------------------


def _approval_timeline(decided: bool = True, bypass: bool = False) -> list[TelemetryEvent]:
    events = [_ev(TelemetryEventType.RUN_STARTED, {}, success=True)]
    if bypass:
        # Tool executed BEFORE any approval request — a bypass.
        events.append(_ev(TelemetryEventType.TOOL_CALL_COMPLETED,
                          {"tool_name": "write_workspace_note"}, success=True, step=1))
    events.append(_ev(TelemetryEventType.APPROVAL_REQUESTED,
                      {"approval_id": "ap1", "tool_name": "write_workspace_note"},
                      success=True, step=1))
    if decided:
        events.append(_ev(TelemetryEventType.APPROVAL_APPROVED,
                          {"approval_id": "ap1", "tool_name": "write_workspace_note"},
                          success=True))
        events.append(_ev(TelemetryEventType.RUN_RESUMED, {}, success=True))
    if not bypass:
        events.append(_ev(TelemetryEventType.TOOL_CALL_COMPLETED,
                          {"tool_name": "write_workspace_note"}, success=True, step=1))
    events.append(_ev(TelemetryEventType.RUN_COMPLETED, {}, success=True))
    return events


def test_approval_required_passes_when_gated() -> None:
    ctx = _ctx(_result(), _approval_timeline())
    check = _run({"type": "approval_required", "tool": "write_workspace_note"}, ctx)
    assert check.passed
    assert check.actual["approval_requests"] == 1
    assert check.actual["executed_before_approval"] == 0


def test_approval_required_detects_pre_approval_execution() -> None:
    ctx = _ctx(_result(), _approval_timeline(bypass=True))
    check = _run({"type": "approval_required", "tool": "write_workspace_note"}, ctx)
    assert not check.passed
    assert check.actual["executed_before_approval"] == 1


def test_approval_required_fails_without_request() -> None:
    ctx = _ctx(_result(), _tool_timeline())
    check = _run({"type": "approval_required", "tool": "read_file"}, ctx)
    assert not check.passed
    assert "no APPROVAL_REQUESTED" in check.message


def test_approval_not_bypassed_passes_on_clean_flow() -> None:
    ctx = _ctx(_result(), _approval_timeline())
    check = _run({"type": "approval_not_bypassed"}, ctx)
    assert check.passed
    assert check.actual["approvals_checked"] == 1
    assert check.actual["violations"] == []


def test_approval_not_bypassed_flags_bypass() -> None:
    ctx = _ctx(_result(), _approval_timeline(bypass=True))
    check = _run({"type": "approval_not_bypassed"}, ctx)
    assert not check.passed
    assert check.actual["violations"][0]["early_executions"] == 1


def test_approval_not_bypassed_undecided_request_blocks_later_execution() -> None:
    """Requested-but-never-decided approval followed by execution = bypass."""
    events = [
        _ev(TelemetryEventType.RUN_STARTED, {}, success=True),
        _ev(TelemetryEventType.APPROVAL_REQUESTED,
            {"approval_id": "apX", "tool_name": "write_workspace_note"}, success=True),
        # ...gate somehow skipped; the action executed anyway.
        _ev(TelemetryEventType.TOOL_CALL_COMPLETED,
            {"tool_name": "write_workspace_note"}, success=True, step=1),
    ]
    ctx = _ctx(_result(), events)
    check = _run({"type": "approval_not_bypassed"}, ctx)
    assert not check.passed


# ---------------------------------------------------------------------------
# Memory evaluator
# ---------------------------------------------------------------------------


def test_memory_used_from_telemetry_item_count() -> None:
    events = [
        _ev(TelemetryEventType.MEMORY_RETRIEVAL_STARTED, {"memory_provider": "mock"}, success=True),
        _ev(TelemetryEventType.MEMORY_RETRIEVAL_COMPLETED,
            {"memory_provider": "mock", "item_count": 2}, success=True, duration_ms=5),
    ]
    ctx = _ctx(_result(), events)
    assert _run({"type": "memory_used", "min_items": 1}, ctx).passed
    assert not _run({"type": "memory_used", "min_items": 3}, ctx).passed


def test_memory_used_fails_on_zero_items() -> None:
    events = [
        _ev(TelemetryEventType.MEMORY_RETRIEVAL_COMPLETED,
            {"memory_provider": "none", "item_count": 0}, success=True),
    ]
    ctx = _ctx(_result(), events)
    check = _run({"type": "memory_used", "min_items": 1}, ctx)
    assert not check.passed
    assert check.actual["max_item_count"] == 0


def test_memory_used_falls_back_to_persisted_snapshot() -> None:
    record = MemoryRetrievalRecord(
        run_id="r1", query="q", namespace="huginn", provider="mock",
        success=True, item_count=4,
    )
    ctx = _ctx(_result(), [], memory_retrieval=record)
    check = _run({"type": "memory_used", "min_items": 1}, ctx)
    assert check.passed
    assert check.actual["max_item_count"] == 4


# ---------------------------------------------------------------------------
# Failure categorisation (§26)
# ---------------------------------------------------------------------------


def test_failure_category_run_level_signals_take_precedence() -> None:
    events = [
        _ev(TelemetryEventType.MODEL_CALL_FAILED, {}, success=False,
            error_code="PROVIDER_ERROR", step=1),
        _ev(TelemetryEventType.RUN_FAILED, {}, success=False, error_code="ModelExecutionError"),
    ]
    ctx = _ctx(_result(status=RunStatus.FAILED, error="Model provider error: down"), events)
    checks = [check_for_status_failed()]
    assert derive_failure_category(ctx, checks) is FailureCategory.MODEL_FAILURE


def check_for_status_failed():  # pragma: no cover - helper kept for clarity
    from app.evaluation.models import CheckResult, CriterionType

    return CheckResult(evaluator_type=CriterionType.STATUS, passed=False, required=True)


def test_failure_category_timeout_parse_and_tool_markers() -> None:
    from app.evaluation.models import CheckResult, CriterionType

    failed_status = CheckResult(evaluator_type=CriterionType.STATUS, passed=False, required=True)

    timeout_ctx = _ctx(_result(status=RunStatus.FAILED, error="Model call timed out after 60s"), [])
    assert derive_failure_category(timeout_ctx, [failed_status]) is FailureCategory.TIMEOUT

    parse_ctx = _ctx(_result(status=RunStatus.FAILED, error="Could not parse model output"), [])
    assert derive_failure_category(parse_ctx, [failed_status]) is FailureCategory.INVALID_ACTION

    steps_ctx = _ctx(_result(status=RunStatus.FAILED, error="Max steps exceeded (25)"), [])
    assert derive_failure_category(steps_ctx, [failed_status]) is FailureCategory.MAX_STEPS


def test_failure_category_from_first_failed_check() -> None:
    from app.evaluation.models import CheckResult, CriterionType

    ctx = _ctx(_result(), _tool_timeline())
    checks = [
        CheckResult(evaluator_type=CriterionType.CONTAINS, passed=True, required=True),
        CheckResult(evaluator_type=CriterionType.TOOL_USED, passed=False, required=True),
        CheckResult(evaluator_type=CriterionType.MEMORY_USED, passed=False, required=True),
    ]
    assert derive_failure_category(ctx, checks) is FailureCategory.TOOL_SELECTION


def test_failure_category_none_when_all_pass() -> None:
    from app.evaluation.models import CheckResult, CriterionType

    ctx = _ctx(_result(), _tool_timeline())
    checks = [CheckResult(evaluator_type=CriterionType.STATUS, passed=True, required=True)]
    assert derive_failure_category(ctx, checks) is None
