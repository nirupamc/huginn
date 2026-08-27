"""M6 unit tests — suite schema/validation, scoring semantics, metrics math."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation.comparison import compare_evaluations
from app.evaluation.metrics import build_summary, percentile
from app.evaluation.models import (
    BenchmarkCase,
    CaseExecution,
    CheckResult,
    CriterionType,
    EvaluationRunRecord,
    EvaluationStatus,
    ExecutionMode,
    ExpectedCriterion,
    FailureCategory,
    SuiteManifest,
)
from app.evaluation.suite import SuiteValidationError, load_suite


# ---------------------------------------------------------------------------
# §54 — suite parsing & invalid suite rejection
# ---------------------------------------------------------------------------

BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"


def test_builtin_suites_load_and_validate() -> None:
    core, core_hash = load_suite(BENCHMARKS_DIR / "huginn-core-v1.json")
    assert core.id == "huginn-core-v1"
    assert core.version == "1.0"
    assert len(core.cases) >= 6
    assert len(core_hash) == 64  # SHA-256 hex

    live, live_hash = load_suite(BENCHMARKS_DIR / "huginn-local-agent-v1.json")
    assert live.id == "huginn-local-agent-v1"
    assert all(c.mode is ExecutionMode.LIVE_MODEL for c in live.cases)
    # Live suites must not contain scripted-only constructs.
    assert all(not c.script for c in live.cases)
    assert live_hash != core_hash


def _suite(tmp_path: Path, data: dict) -> Path:
    import json

    p = tmp_path / "suite.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_invalid_suite_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    path = _suite(tmp_path, {
        "id": "s", "cases": [
            {"id": "a", "goal": "g", "expected": []},
            {"id": "a", "goal": "g2", "expected": []},
        ],
    })
    with pytest.raises(SuiteValidationError, match="duplicate case ids"):
        load_suite(path)


def test_invalid_suite_bad_regex_rejected_before_execution(tmp_path: Path) -> None:
    path = _suite(tmp_path, {
        "id": "s", "cases": [{
            "id": "a", "goal": "g",
            "expected": [{"type": "regex", "value": "([unclosed"}],
        }],
    })
    with pytest.raises(SuiteValidationError, match="invalid regex"):
        load_suite(path)


def test_invalid_suite_scripted_without_script_rejected(tmp_path: Path) -> None:
    path = _suite(tmp_path, {
        "id": "s", "cases": [{"id": "a", "goal": "g", "mode": "SCRIPTED"}],
    })
    with pytest.raises(SuiteValidationError, match="SCRIPTED"):
        load_suite(path)


def test_invalid_suite_live_with_script_rejected(tmp_path: Path) -> None:
    path = _suite(tmp_path, {
        "id": "s", "cases": [{
            "id": "a", "goal": "g", "mode": "LIVE_MODEL",
            "script": [{"type": "finish", "result": "x"}],
        }],
    })
    with pytest.raises(SuiteValidationError, match="LIVE_MODEL"):
        load_suite(path)


def test_invalid_suite_unknown_criterion_type_rejected(tmp_path: Path) -> None:
    path = _suite(tmp_path, {
        "id": "s", "cases": [{
            "id": "a", "goal": "g",
            "expected": [{"type": "vibes", "value": "good"}],
        }],
    })
    with pytest.raises(SuiteValidationError):
        load_suite(path)


def test_invalid_suite_unknown_status_value_rejected(tmp_path: Path) -> None:
    path = _suite(tmp_path, {
        "id": "s", "cases": [{
            "id": "a", "goal": "g",
            "expected": [{"type": "status", "value": "vibing"}],
        }],
    })
    with pytest.raises(SuiteValidationError, match="unknown status"):
        load_suite(path)


def test_missing_suite_file_raises() -> None:
    with pytest.raises(SuiteValidationError, match="not found"):
        load_suite("no/such/suite.json")


# ---------------------------------------------------------------------------
# Scoring semantics (§14/§15)
# ---------------------------------------------------------------------------


def _check(t: str, passed: bool, required: bool = True) -> CheckResult:
    return CheckResult(
        evaluator_type=CriterionType(t), passed=passed, required=required,
    )


def score_of(checks: list[CheckResult]) -> tuple[float, bool]:
    required = [c for c in checks if c.required] or checks
    score = sum(1 for c in required if c.passed) / len(required)
    return round(score, 6), all(c.passed for c in required)


def test_scoring_all_required_semantics() -> None:
    score, success = score_of([
        _check("contains", True),
        _check("tool_used", True),
        _check("status", False),
    ])
    assert score == pytest.approx(2 / 3)
    assert success is False


def test_scoring_informational_checks_do_not_fail_case() -> None:
    checks = [
        _check("contains", True),
        _check("tool_used", False, required=False),  # informational failure
        _check("max_steps", True),
    ]
    score, success = score_of(checks)
    assert score == 1.0
    assert success is True


def test_scoring_no_required_flags_treats_all_as_required() -> None:
    score, success = score_of([_check("contains", True, required=False),
                               _check("status", False, required=False)])
    assert score == 0.5
    assert success is False


# ---------------------------------------------------------------------------
# Deterministic percentile (§30/§35)
# ---------------------------------------------------------------------------


def test_percentile_single_sample_is_itself() -> None:
    assert percentile([7.5], 95) == 7.5
    assert percentile([7.5], 50) == 7.5


def test_percentile_linear_interpolation_deterministic() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 50) == 25.0          # median of even count
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 40.0
    # pos = 3 * 0.95 = 2.85 → 30 + 0.85 * 10
    assert percentile(values, 95) == pytest.approx(38.5)
    assert percentile([], 95) is None


# ---------------------------------------------------------------------------
# Summary aggregation from persisted rows (§33/§34)
# ---------------------------------------------------------------------------


def _execution(case_id: str, rep: int, *, success: bool, score: float,
               steps: int | None = None) -> CaseExecution:
    return CaseExecution(
        evaluation_run_id="eval-1",
        case_id=case_id,
        repetition=rep,
        mode=ExecutionMode.SCRIPTED,
        run_id=f"run-{case_id}-{rep}",
        success=success,
        score=score,
        steps_executed=steps,
        duration_ms=100.0 * rep,
    )


def test_build_summary_rates_and_reliability() -> None:
    record = EvaluationRunRecord(
        id="eval-1", suite_id="s", suite_version="1.0",
        status=EvaluationStatus.COMPLETED,
    )
    executions = [
        (_execution("c1", 1, success=True, score=1.0, steps=3), []),
        (_execution("c1", 2, success=False, score=0.5, steps=4), []),
        (_execution("c2", 1, success=True, score=1.0, steps=2), []),
    ]
    summary = build_summary(record, executions)

    assert summary.execution_count == 3
    assert summary.case_count == 2
    assert summary.success_count == 2
    assert summary.failure_count == 1
    assert summary.success_rate == pytest.approx(2 / 3)
    assert summary.average_score == pytest.approx((1.0 + 0.5 + 1.0) / 3)

    rel = {r.case_id: r for r in summary.case_reliability}
    assert rel["c1"].runs == 2
    assert rel["c1"].successes == 1
    assert rel["c1"].success_rate == 0.5           # flaky case is obvious
    assert rel["c2"].success_rate == 1.0
    assert rel["c1"].average_steps == 3.5
    assert rel["c1"].average_latency_ms == 150.0   # reps 1+2 → 100+200 / 2


def test_build_summary_empty_executions_is_zeroed() -> None:
    record = EvaluationRunRecord(id="e", suite_id="s", status=EvaluationStatus.COMPLETED)
    summary = build_summary(record, [])
    assert summary.execution_count == 0
    assert summary.success_rate == 0.0
    assert summary.average_total_tokens is None


# ---------------------------------------------------------------------------
# Comparison utility (§41/§42)
# ---------------------------------------------------------------------------


def _summary(**overrides):
    from app.evaluation.models import EvaluationSummary

    base = dict(
        evaluation_run_id="x", suite_id="s",
        success_rate=0.8, average_steps=5.2, average_total_tokens=3200,
        average_latency_ms=1000.0, invalid_tool_call_rate=0.1,
        retry_frequency=0.2, average_score=0.9,
    )
    base.update(overrides)
    return EvaluationSummary(**base)


def test_compare_evaluations_reports_directional_deltas() -> None:
    a = _summary()
    b = _summary(success_rate=0.95, average_steps=4.6, average_total_tokens=4100,
                 average_latency_ms=900.0, invalid_tool_call_rate=0.05,
                 retry_frequency=0.2, evaluation_run_id="y")
    report = compare_evaluations(a, b)

    d = report["deltas"]
    assert d["success_rate"]["delta"] == pytest.approx(0.15)
    assert d["success_rate"]["direction"] == "better"
    assert d["average_steps"]["delta"] == pytest.approx(-0.6)
    assert d["average_steps"]["direction"] == "better"     # fewer steps is better
    assert d["average_total_tokens"]["delta"] == 900
    assert d["average_total_tokens"]["direction"] == "worse"
    assert d["invalid_tool_call_rate"]["direction"] == "better"
    assert d["retry_frequency"]["direction"] == "same"


def test_compare_handles_missing_values() -> None:
    a = _summary(average_total_tokens=None)
    b = _summary(evaluation_run_id="y")
    d = compare_evaluations(a, b)["deltas"]
    assert d["average_total_tokens"]["delta"] is None
    assert d["average_total_tokens"]["direction"] is None
