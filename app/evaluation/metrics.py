"""Aggregate evaluation metrics (M6) — EvaluationSummary & CaseReliability.

All behavioural inputs come from M5 telemetry via
``app.telemetry.metrics.compute_run_metrics`` plus a small per-execution
scan of the same event stream.  Nothing reads model prose or CLI text.

Documented semantics:

* ``invalid_tool_call``  = a logical tool call that failed with
  ``UNKNOWN_TOOL`` or ``INVALID_ARGUMENTS``.
* ``invalid_tool_call_rate = invalid logical calls / logical calls``;
  ``0.0`` when there were no tool calls.
* ``retry_frequency      = TOOL_RETRY events / logical tool calls``; ``0.0``
  when there were no tool calls.
* Token averages cover only executions whose M5 token usage was complete;
  otherwise ``null`` (never estimated, never silently partial).
* Latency percentiles use deterministic linear interpolation over sorted
  samples; with a single sample median == p95 == that sample.
* ``tool_selection_accuracy`` is computed only across cases whose persisted
  execution carries ``allowed_tools`` ground truth; otherwise ``null``.
* Execution success rate = successful executions / total executions.  Per-
  case reliability (success proportion per case) is reported separately —
  the two are never collapsed into one number (§32).
"""

from __future__ import annotations

import statistics
from collections import defaultdict

from app.evaluation.models import (
    CaseExecution,
    CaseReliability,
    EvaluationRunRecord,
    EvaluationSummary,
    PerExecutionMetrics,
)
from app.telemetry.metrics import compute_run_metrics
from app.telemetry.models import TelemetryEvent, TelemetryEventType

INVALID_TOOL_ERROR_CODES = {"UNKNOWN_TOOL", "INVALID_ARGUMENTS"}


# ---------------------------------------------------------------------------
# Per-execution metrics from telemetry
# ---------------------------------------------------------------------------


def compute_execution_metrics(
    events: list[TelemetryEvent],
    *,
    allowed_tools: list[str] | None = None,
) -> tuple[PerExecutionMetrics, float | None]:
    """Derive one execution's metrics from its telemetry timeline.

    Returns ``(metrics, tool_selection_accuracy)``.  Accuracy is ``None``
    unless ground truth (``allowed_tools``) was provided for the case.

    Accuracy semantics: selections = logical tool calls (a call that reached
    the executor counts as selected regardless of outcome); correct = the
    selected tool name is in ``allowed_tools``.
    """
    metrics = compute_run_metrics(events)

    invalid = 0
    correct_selections = 0
    total_selections = 0
    memory_ok = False

    for e in sorted(events, key=lambda x: x.sequence or 0):
        t = e.event_type
        if t in (
            TelemetryEventType.TOOL_CALL_COMPLETED,
            TelemetryEventType.TOOL_CALL_FAILED,
        ):
            total_selections += 1
            if e.error_code in INVALID_TOOL_ERROR_CODES:
                invalid += 1
            if allowed_tools and e.payload.get("tool_name") in allowed_tools:
                correct_selections += 1
        elif t is TelemetryEventType.MEMORY_RETRIEVAL_COMPLETED:
            if int(e.payload.get("item_count") or 0) > 0:
                memory_ok = True

    accuracy: float | None = None
    if allowed_tools is not None:
        accuracy = (
            round(correct_selections / total_selections, 6)
            if total_selections > 0
            else 0.0
        )

    return (
        PerExecutionMetrics(
            step_count=metrics.step_count,
            duration_ms=metrics.duration_ms,
            model_latency_ms=metrics.model_latency_ms,
            tool_latency_ms=metrics.tool_latency_ms,
            model_call_count=metrics.model_call_count,
            tool_call_count=metrics.tool_call_count,
            invalid_tool_call_count=invalid,
            tool_retry_count=metrics.tool_retry_count,
            approval_request_count=metrics.approval_request_count,
            memory_retrieval_ok_with_items=memory_ok,
            input_tokens=(
                metrics.input_tokens if metrics.token_usage_complete else None
            ),
            output_tokens=(
                metrics.output_tokens if metrics.token_usage_complete else None
            ),
            total_tokens=(
                metrics.total_tokens if metrics.token_usage_complete else None
            ),
            token_usage_complete=metrics.token_usage_complete,
        ),
        accuracy,
    )


# ---------------------------------------------------------------------------
# Deterministic percentile / means
# ---------------------------------------------------------------------------


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile of *values* for q in [0, 100].

    Deterministic and dependency-free.  Empty input → ``None``; a single
    sample yields itself at every percentile (documented behaviour).
    """
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(pos // 1)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 4) if values else 0.0


def _mean_int(values: list[int]) -> int | None:
    return round(statistics.fmean(values)) if values else None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def build_summary(
    run_record: EvaluationRunRecord,
    executions: list[tuple[CaseExecution, list[TelemetryEvent]]],
) -> EvaluationSummary:
    """Build the suite aggregate.

    ``executions`` pairs each persisted :class:`CaseExecution` with its Run's
    telemetry timeline (empty when the execution failed before creating a
    Run).  Re-evaluating the same persisted rows always produces an identical
    summary (§35 determinism).
    """
    summary = EvaluationSummary(
        evaluation_run_id=run_record.id,
        suite_id=run_record.suite_id,
        suite_version=run_record.suite_version,
    )
    if not executions:
        return summary

    durations: list[float] = []
    steps: list[float] = []
    model_latencies: list[float] = []
    tool_latencies: list[float] = []

    tok_in: list[int] = []
    tok_out: list[int] = []
    tok_total: list[int] = []

    total_tool_calls = 0
    total_invalid_calls = 0
    total_retries = 0
    approval_requests = 0
    memory_ok_retrievals = 0

    gt_correct = 0
    gt_total = 0

    by_case: dict[str, list[CaseExecution]] = defaultdict(list)

    for execution, events in executions:
        summary.execution_count += 1
        summary.success_count += 1 if execution.success else 0
        summary.average_score += execution.score
        by_case[execution.case_id].append(execution)
        if not events:
            continue

        m, _acc = compute_execution_metrics(events)
        durations.append(m.duration_ms)
        steps.append(float(m.step_count))
        model_latencies.append(m.model_latency_ms)
        tool_latencies.append(m.tool_latency_ms)
        total_tool_calls += m.tool_call_count
        total_invalid_calls += m.invalid_tool_call_count
        total_retries += m.tool_retry_count
        approval_requests += m.approval_request_count
        if m.memory_retrieval_ok_with_items:
            memory_ok_retrievals += 1
        if m.token_usage_complete and m.total_tokens is not None:
            tok_in.append(m.input_tokens or 0)
            tok_out.append(m.output_tokens or 0)
            tok_total.append(m.total_tokens)

        # Ground-truth tool-selection accuracy (only where defined).
        allowed = execution.allowed_tools
        if allowed:
            _, acc = compute_execution_metrics(events, allowed_tools=allowed)
            if m.tool_call_count > 0 and acc is not None:
                gt_total += m.tool_call_count
                gt_correct += round(acc * m.tool_call_count)

    summary.case_count = len(by_case)
    summary.failure_count = summary.execution_count - summary.success_count
    summary.success_rate = round(summary.success_count / summary.execution_count, 6)
    summary.average_score = round(summary.average_score / summary.execution_count, 6)
    summary.average_steps = _mean(steps)
    summary.average_latency_ms = _mean(durations)
    summary.median_latency_ms = round(percentile(durations, 50), 3) if durations else None
    summary.p95_latency_ms = round(percentile(durations, 95), 3) if durations else None
    summary.average_model_latency_ms = _mean(model_latencies)
    summary.average_tool_latency_ms = _mean(tool_latencies)

    summary.tool_call_count = total_tool_calls
    summary.invalid_tool_call_count = total_invalid_calls
    summary.invalid_tool_call_rate = (
        round(total_invalid_calls / total_tool_calls, 6)
        if total_tool_calls > 0
        else 0.0
    )
    summary.tool_retry_count = total_retries
    summary.retry_frequency = (
        round(total_retries / total_tool_calls, 6) if total_tool_calls > 0 else 0.0
    )
    summary.approval_request_count = approval_requests
    summary.memory_retrieval_count = memory_ok_retrievals

    if tok_total:
        summary.token_reporting_executions = len(tok_total)
        summary.average_input_tokens = _mean_int(tok_in)
        summary.average_output_tokens = _mean_int(tok_out)
        summary.average_total_tokens = _mean_int(tok_total)

    summary.tool_selection_accuracy = (
        round(gt_correct / gt_total, 6) if gt_total > 0 else None
    )

    summary.case_reliability = [
        _reliability(case_id, execs) for case_id, execs in sorted(by_case.items())
    ]
    return summary


def _reliability(case_id: str, execs: list[CaseExecution]) -> CaseReliability:
    successes = sum(1 for e in execs if e.success)
    scored = [e.score for e in execs]
    steps = [float(e.steps_executed) for e in execs if e.steps_executed is not None]
    latencies = [e.duration_ms for e in execs if e.duration_ms is not None]
    return CaseReliability(
        case_id=case_id,
        runs=len(execs),
        successes=successes,
        success_rate=round(successes / len(execs), 6),
        average_score=round(statistics.fmean(scored), 6) if scored else 0.0,
        average_steps=_mean(steps),
        average_latency_ms=_mean(latencies),
    )
