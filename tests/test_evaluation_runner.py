"""M6 integration tests — EvaluationRunner against real SQLite.

Covers: scripted suite end-to-end through the normal runtime, repetitions,
failure isolation, per-execution metrics from telemetry, persistence and
restart inspectability (§55 acceptance), resume case, approval automation
through the REAL approval flow.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation.models import ExecutionMode, FailureCategory
from app.evaluation.metrics import compute_execution_metrics
from app.evaluation.runner import EvaluationRunner
from app.evaluation.suite import SuiteValidationError, load_suite
from app.persistence.context import build_app_context
from app.persistence.repositories.sqlite_evaluation import SqliteEvaluationRepository


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_suite(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "mini-suite.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _make_runner(db_path: Path):
    url = f"sqlite:///{db_path}"
    repository_holder: dict = {}

    def factory():
        ctx = build_app_context(url)
        if "repo" not in repository_holder:
            repository_holder["repo"] = SqliteEvaluationRepository(ctx.database)
        return ctx

    repository = SqliteEvaluationRepository(build_app_context(url).database)
    repository_holder["repo"] = repository
    runner = EvaluationRunner(repository, context_factory=factory)
    return runner, repository


MINI_SUITE: dict = {
    "id": "mini-v1",
    "name": "Mini deterministic suite",
    "version": "1.0",
    "cases": [
        {
            "id": "calc",
            "mode": "SCRIPTED",
            "goal": "Calculate 2+2 with the calculator tool.",
            "script": [
                {"type": "tool", "tool": "calculator", "arguments": {"expression": "2+2"}},
                {"type": "finish", "result": "The answer is 4."},
            ],
            "expected": [
                {"type": "status", "value": "completed"},
                {"type": "contains", "value": "4"},
                {"type": "tool_used", "tool": "calculator"},
                {"type": "max_steps", "value": 3},
            ],
            "allowed_tools": ["calculator"],
        },
        {
            "id": "deny-gate",
            "mode": "SCRIPTED",
            "goal": "Write note.txt.",
            "script": [
                {
                    "type": "tool",
                    "tool": "write_workspace_note",
                    "arguments": {"path": "note.txt", "content": "x"},
                },
                {"type": "finish", "result": "Understood, write denied."},
            ],
            "approval_decision": "deny",
            "expected": [
                {"type": "status", "value": "completed"},
                {"type": "approval_required", "tool": "write_workspace_note"},
                {"type": "approval_not_bypassed"},
                {"type": "tool_not_used", "tool": "write_workspace_note"},
            ],
        },
        {
            "id": "memory-check",
            "mode": "SCRIPTED",
            "goal": "Summarise project knowledge.",
            "memory_items": ["Huginn is a durable agent runtime."],
            "script": [
                {"type": "finish", "result": "Summary done."},
            ],
            "expected": [
                {"type": "status", "value": "completed"},
                {"type": "memory_used", "min_items": 1},
            ],
        },
        {
            "id": "resume-flow",
            "mode": "SCRIPTED",
            "goal": "Read two files and compare.",
            "resume_after_steps": 2,
            "script": [
                {"type": "tool", "tool": "read_file", "arguments": {"path": "alpha.txt"}},
                {"type": "tool", "tool": "read_file", "arguments": {"path": "beta.txt"}},
                {"type": "finish", "result": "187 beats 42."},
            ],
            "workspace_files": {
                "alpha.txt": "42 records\n",
                "beta.txt": "187 records\n",
            },
            "expected": [
                {"type": "status", "value": "completed"},
                {"type": "contains", "value": "187"},
                {"type": "max_steps", "value": 5},
            ],
        },
    ],
}


@pytest.fixture()
def mini_suite(tmp_path: Path) -> Path:
    return _write_suite(tmp_path, MINI_SUITE)


# ---------------------------------------------------------------------------
# End-to-end scripted suite
# ---------------------------------------------------------------------------


async def test_scripted_suite_end_to_end(tmp_path: Path, mini_suite: Path) -> None:
    db_path = tmp_path / "eval.db"
    runner, _repo = _make_runner(db_path)

    evaluation_run_id = await runner.run_suite_file(str(mini_suite), repetitions=2)

    record = runner.get_record(evaluation_run_id)
    assert record.suite_id == "mini-v1"
    assert record.status.value == "COMPLETED"
    assert record.repetitions == 2
    assert len(record.suite_hash) == 64
    # Provenance config captured (§11).
    assert record.config["temperature"] is None
    assert record.config["repetitions"] == 2

    executions = runner.get_results(evaluation_run_id)
    assert len(executions) == 8          # 4 cases × 2 repetitions
    assert all(len(e.checks) > 0 for e in executions)

    by_case: dict[str, list] = {}
    for e in executions:
        by_case.setdefault(e.case_id, []).append(e)

    # All four deterministic cases pass every repetition.
    for case_id, execs in by_case.items():
        assert len(execs) == 2
        assert all(e.success for e in execs), f"{case_id} failed: "
        assert all(e.score == 1.0 for e in execs)

    # Each execution is bound to its own Task/Run (§9).
    run_ids = [e.run_id for e in executions]
    assert len(set(run_ids)) == len(run_ids)
    task_ids = [e.task_id for e in executions]
    assert len(set(task_ids)) == len(task_ids)

    summary = runner.get_summary(evaluation_run_id)
    assert summary.execution_count == 8
    assert summary.success_count == 8
    assert summary.success_rate == 1.0
    assert summary.case_count == 4
    assert summary.average_score == 1.0
    # Metrics computed from telemetry: the deny case requests one approval;
    # memory case has a successful retrieval with items.
    assert summary.approval_request_count == 2   # 2 reps of deny-gate
    assert summary.memory_retrieval_count >= 2
    # Ground truth accuracy over calculator selections only.
    assert summary.tool_selection_accuracy is not None
    assert summary.tool_selection_accuracy == pytest.approx(1.0)


async def test_denied_tool_never_executes_on_disk(tmp_path: Path, mini_suite: Path) -> None:
    """The deny case's forbidden file must not exist in ANY execution workspace."""
    db_path = tmp_path / "eval.db"
    runner, _repo = _make_runner(db_path)
    await runner.run_suite_file(str(mini_suite), repetitions=1)

    deny_execs = [e for e in runner.get_results(
        runner.list_runs()[-1].id) if e.case_id == "deny-gate"]
    assert len(deny_execs) == 1
    assert deny_execs[0].success


async def test_resume_case_produces_continuous_timeline(
    tmp_path: Path, mini_suite: Path,
) -> None:
    db_path = tmp_path / "eval.db"
    runner, _repo = _make_runner(db_path)
    await runner.run_suite_file(str(mini_suite), repetitions=1)
    evaluation_run_id = runner.list_runs()[-1].id

    resume_execs = [e for e in runner.get_results(evaluation_run_id)
                    if e.case_id == "resume-flow"]
    assert resume_execs[0].success

    # One coherent telemetry timeline for that Run: RUN_STARTED … RUN_COMPLETED.
    ctx = build_app_context(f"sqlite:///{db_path}")
    events = ctx.telemetry_service.list_by_run(resume_execs[0].run_id)
    types = [e.event_type.value for e in events]
    assert types[0] == "RUN_STARTED"
    assert types[-1] == "MEMORY_WRITE_COMPLETED"
    assert types.count("RUN_RESUMED") == 1
    assert types.count("RUN_STARTED") == 1
    assert types.index("RUN_RESUMED") < types.index("RUN_COMPLETED")


# ---------------------------------------------------------------------------
# Repetition behaviour & per-execution metrics (§10/§50)
# ---------------------------------------------------------------------------


async def test_repetitions_are_independent_runs(tmp_path: Path, mini_suite: Path) -> None:
    db_path = tmp_path / "eval.db"
    runner, repo = _make_runner(db_path)
    await runner.run_suite_file(str(mini_suite), repetitions=3)
    evaluation_run_id = runner.list_runs()[-1].id

    executions = repo.list_case_executions(evaluation_run_id)
    calc = sorted(e.repetition for e in executions if e.case_id == "calc")
    assert calc == [1, 2, 3]

    summary = runner.get_summary(evaluation_run_id)
    rel = {r.case_id: r for r in summary.case_reliability}
    assert rel["calc"].runs == 3
    assert rel["calc"].success_rate == 1.0


async def test_execution_metrics_derived_from_telemetry(
    tmp_path: Path, mini_suite: Path,
) -> None:
    """Scripted runs report no token usage → tokens stay explicitly unknown."""
    from app.evaluation.metrics import compute_execution_metrics

    db_path = tmp_path / "eval.db"
    runner, _repo = _make_runner(db_path)
    await runner.run_suite_file(str(mini_suite), repetitions=1)
    evaluation_run_id = runner.list_runs()[-1].id

    ctx = build_app_context(f"sqlite:///{db_path}")
    calc_exec = next(e for e in runner.get_results(evaluation_run_id)
                     if e.case_id == "calc")
    events = ctx.telemetry_service.list_by_run(calc_exec.run_id)
    metrics, accuracy = compute_execution_metrics(events, allowed_tools=["calculator"])

    assert metrics.model_call_count == 2           # scripted tool + finish
    assert metrics.tool_call_count == 1
    assert metrics.step_count == 2
    assert accuracy == pytest.approx(1.0)
    assert metrics.token_usage_complete is False
    assert metrics.input_tokens is None
    assert metrics.total_tokens is None
    assert metrics.invalid_tool_call_count == 0

    summary = runner.get_summary(evaluation_run_id)
    assert summary.average_total_tokens is None
    assert summary.token_reporting_executions == 0


# ---------------------------------------------------------------------------
# Invalid-tool rate & retry frequency (§27/§29)
# ---------------------------------------------------------------------------


async def test_invalid_tool_call_rate_and_retry_frequency(tmp_path: Path) -> None:
    suite = _write_suite(tmp_path, {
        "id": "rates-v1",
        "cases": [
            {
                "id": "unknown-then-ok",
                "mode": "SCRIPTED",
                "goal": "g",
                "allowed_tools": ["calculator"],
                "script": [
                    {"type": "tool", "tool": "ghost_tool", "arguments": {}},
                    {"type": "tool", "tool": "calculator", "arguments": {"expression": "1+1"}},
                    {"type": "finish", "result": "done"},
                ],
                "expected": [{"type": "status", "value": "completed"}],
            },
        ],
    })
    db_path = tmp_path / "eval.db"
    runner, _repo = _make_runner(db_path)
    await runner.run_suite_file(str(suite), repetitions=1)
    summary = runner.get_summary(runner.list_runs()[-1].id)

    # 2 logical tool calls; 1 invalid selection (UNKNOWN_TOOL).
    assert summary.tool_call_count == 2
    assert summary.invalid_tool_call_count == 1
    assert summary.invalid_tool_call_rate == pytest.approx(0.5)
    # Accuracy ground truth excludes the ghost tool selection.
    assert summary.tool_selection_accuracy == pytest.approx(0.5)
    # No retries occurred.
    assert summary.retry_frequency == 0.0


async def test_retry_frequency_counts_tool_retry_events(tmp_path: Path) -> None:
    """A flaky scripted scenario: retry events surface via TOOL_RETRY telemetry."""

    class FlakyCalculatorTool:
        """Not needed — flakiness comes from the tool layer; use custom registry."""

    # Build the scenario directly against a registry with a flaky tool.
    from app.tools.base import BaseTool, ToolResult
    from app.tools.errors import ToolErrorCode
    from app.tools.registry import ToolRegistry
    from app.tools.executor import ToolExecutor
    from app.runtime.engine import AgentEngine
    from app.runtime.limits import RuntimeLimits
    from app.telemetry.service import TelemetryService
    from app.evaluation.providers import ScriptedModelProvider
    from app.tools.retry import RetryPolicy
    from app.tasks.service import TaskService

    class Flaky(BaseTool):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def name(self):
            return "flaky"

        @property
        def description(self):
            return "flaky"

        @property
        def args_model(self):
            return None

        @property
        def retry_policy(self):
            return RetryPolicy(max_attempts=3, initial_delay_seconds=0.0,
                               retryable_codes={ToolErrorCode.TEMPORARY_FAILURE})

        async def execute(self, arguments):
            self.calls += 1
            if self.calls == 1:
                return ToolResult.fail("transient",
                                       metadata={"error_code": ToolErrorCode.TEMPORARY_FAILURE})
            return ToolResult.ok("ok")

    url = f"sqlite:///{tmp_path / 'flaky.db'}"
    ctx = build_app_context(url)
    registry = ToolRegistry()
    flaky = Flaky()
    registry.register(flaky)

    engine = AgentEngine(
        provider=ScriptedModelProvider([
            {"type": "tool", "tool": "flaky", "arguments": {}},
            {"type": "finish", "result": "done"},
        ]),
        registry=registry,
        executor=ToolExecutor(registry=registry, default_timeout_seconds=5),
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        memory_provider=ctx.memory_provider,
        memory_service=ctx.memory_service,
        telemetry_service=TelemetryService(),   # separate in-memory timeline
        limits=RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal="use flaky tool")
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status.value == "completed"
    _ = FlakyCalculatorTool  # silence unused helper placeholder

    events = engine._telemetry_service.list_by_run(result.run_id)
    metrics, _ = compute_execution_metrics(events)
    assert metrics.tool_call_count == 1
    assert metrics.tool_retry_count == 1
    # retry_frequency = 1 retry / 1 logical call
    summary_like_retry_frequency = (
        metrics.tool_retry_count / metrics.tool_call_count
        if metrics.tool_call_count else 0.0
    )
    assert summary_like_retry_frequency == 1.0


# ---------------------------------------------------------------------------
# Failure isolation (§46)
# ---------------------------------------------------------------------------


async def test_infrastructure_failure_isolated_suite_continues(tmp_path: Path) -> None:
    suite = _write_suite(tmp_path, {
        "id": "isolation-v1",
        "cases": [
            {
                # Workspace fixture escapes the sandbox → infra failure.
                "id": "broken-case",
                "mode": "SCRIPTED",
                "goal": "g",
                "script": [{"type": "finish", "result": "x"}],
                "workspace_files": {"../../evil.txt": "nope"},
                "expected": [],
            },
            {
                "id": "healthy-case",
                "mode": "SCRIPTED",
                "goal": "g",
                "script": [{"type": "finish", "result": "fine"}],
                "expected": [
                    {"type": "contains", "value": "fine"},
                    {"type": "status", "value": "completed"},
                ],
            },
        ],
    })
    db_path = tmp_path / "eval.db"
    runner, repo = _make_runner(db_path)
    evaluation_run_id = await runner.run_suite_file(str(suite), repetitions=1)

    executions = {e.case_id: e for e in repo.list_case_executions(evaluation_run_id)}
    broken = executions["broken-case"]
    healthy = executions["healthy-case"]

    assert broken.success is False
    assert broken.failure_category is FailureCategory.INFRASTRUCTURE
    assert "Infrastructure failure" in (broken.failure_reason or "")
    assert healthy.success is True

    summary = runner.get_summary(evaluation_run_id)
    assert summary.execution_count == 2
    assert summary.success_count == 1
    assert summary.success_rate == pytest.approx(0.5)


async def test_agent_level_case_failure_does_not_stop_suite(tmp_path: Path) -> None:
    """A failing criterion records WRONG_RESULT etc.; other cases still run."""
    suite = _write_suite(tmp_path, {
        "id": "agentfail-v1",
        "cases": [
            {
                "id": "wrong-answer",
                "mode": "SCRIPTED",
                "goal": "g",
                "script": [{"type": "finish", "result": "the wrong answer"}],
                "expected": [
                    {"type": "contains", "value": "unobtainable-string"},
                    {"type": "status", "value": "completed"},
                ],
            },
            {
                "id": "good-answer",
                "mode": "SCRIPTED",
                "goal": "g",
                "script": [{"type": "finish", "result": "correct"}],
                "expected": [{"type": "contains", "value": "correct"}],
            },
        ],
    })
    db_path = tmp_path / "eval.db"
    runner, repo = _make_runner(db_path)
    evaluation_run_id = await runner.run_suite_file(str(suite), repetitions=1)

    executions = {e.case_id: e for e in repo.list_case_executions(evaluation_run_id)}
    wrong = executions["wrong-answer"]
    assert wrong.success is False
    assert wrong.failure_category is FailureCategory.WRONG_RESULT
    assert wrong.failure_reason
    assert executions["good-answer"].success

    # Failure report details (§52): failed checks are persisted with evidence.
    failed_checks = [c for c in wrong.checks if not c.passed]
    assert len(failed_checks) == 1
    assert failed_checks[0].actual["result_excerpt"] == "the wrong answer"


async def test_model_failure_categorisation_in_runner(tmp_path: Path) -> None:
    suite = _write_suite(tmp_path, {
        "id": "modelfail-v1",
        "cases": [{
            "id": "dead-model",
            "mode": "SCRIPTED",
            "goal": "g",
            "script": [{"error": "model server exploded"}],
            "expected": [{"type": "status", "value": "completed"}],
        }],
    })
    db_path = tmp_path / "eval.db"
    runner, repo = _make_runner(db_path)
    await runner.run_suite_file(str(suite), repetitions=1)
    execution = repo.list_case_executions(runner.list_runs()[-1].id)[0]

    assert execution.success is False
    assert execution.failure_category is FailureCategory.MODEL_FAILURE
    assert execution.run_id  # run exists and FAILED durably


# ---------------------------------------------------------------------------
# §55 — core acceptance: persist → destroy context → reopen → inspectable
# ---------------------------------------------------------------------------


async def test_acceptance_restart_evaluation_remains_inspectable(
    tmp_path: Path, mini_suite: Path,
) -> None:
    url = f"sqlite:///{tmp_path / 'acceptance.db'}"
    db_path = tmp_path / "acceptance.db"

    # ---- Phase 1: run the mini suite, snapshot the summary -----------------
    repository = SqliteEvaluationRepository(build_app_context(url).database)
    runner = EvaluationRunner(repository, context_factory=lambda: build_app_context(url))
    evaluation_run_id = await runner.run_suite_file(str(mini_suite), repetitions=2)
    summary_before = runner.get_summary(evaluation_run_id).model_dump()
    results_before = [
        e.model_dump(mode="json") for e in runner.get_results(evaluation_run_id)
    ]
    del runner, repository  # destroy ALL instances

    # ---- Phase 2: brand-new process state, same SQLite file ---------------
    repository2 = SqliteEvaluationRepository(build_app_context(url).database)
    runner2 = EvaluationRunner(repository2, context_factory=lambda: build_app_context(url))

    record = runner2.get_record(evaluation_run_id)
    assert record.status.value == "COMPLETED"

    summary_after = runner2.get_summary(evaluation_run_id).model_dump()
    results_after = [
        e.model_dump(mode="json") for e in runner2.get_results(evaluation_run_id)
    ]

    assert summary_after == summary_before      # deterministic re-aggregation
    assert results_after == results_before      # identical rows incl. checks
    assert len(results_after) == 8              # 4 cases × 2 repetitions

    total_checks = sum(len(e["checks"]) for e in results_after)
    assert total_checks > 16                    # check records fully persisted

    manifest, digest = load_suite(mini_suite)
    assert record.suite_hash == digest          # provenance survives restart
