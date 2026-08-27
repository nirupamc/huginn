"""M5 tests — observability and tracing.

Coverage map (spec section → test):

    §34  recursive secret redaction        — test_redact_* / service-level
    §35  core acceptance timeline+metrics  — test_core_timeline_and_metrics
    §36  retry telemetry                   — test_retry_telemetry_counts
    §37  approval telemetry order          — test_approval_timeline_order
    §38  denial telemetry                  — test_denial_timeline
    §39  memory failure                    — test_memory_failure_does_not_fail_run
    §40  model failure                     — test_model_failure_telemetry
    §17/§41 restart continuity             — test_restart_timeline_continuity
    §19  approval restart continuity       — test_approval_restart_timeline
    §21/§20 token semantics                — test_token_usage_semantics
    §24  logical vs attempt counts         — covered by retry test

All tests use deterministic fakes; restart tests use real SQLite files.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.models.base import Usage
from app.persistence.context import build_app_context
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.telemetry.metrics import RunMetrics, compute_run_metrics
from app.telemetry.models import TelemetryEvent, TelemetryEventType
from app.telemetry.redaction import REDACTED, redact
from app.telemetry.service import InMemoryTelemetryRepository, TelemetryService
from app.tools.base import BaseTool, ToolResult, ToolRisks
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from tests.fakes import (
    MockMemoryProvider,
    MockModelProvider,
    make_finish_response,
    make_tool_response,
)


# ---------------------------------------------------------------------------
# Fakes & helpers
# ---------------------------------------------------------------------------


class FlakyWithPolicy(BaseTool):
    """TEMPORARY_FAILURE on the first attempt, then success."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self):
        return "flaky_tool"

    @property
    def description(self):
        return "fails once then succeeds"

    @property
    def args_model(self):
        return None

    @property
    def retry_policy(self):
        from app.tools.errors import ToolErrorCode
        from app.tools.retry import RetryPolicy

        return RetryPolicy(
            max_attempts=3,
            initial_delay_seconds=0.0,
            retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
        )

    async def execute(self, arguments: dict) -> ToolResult:
        self.calls += 1
        if self.calls == 1:
            return ToolResult.fail(
                "transient",
                metadata={"error_code": __import__("app.tools.errors", fromlist=["ToolErrorCode"]).ToolErrorCode.TEMPORARY_FAILURE},
            )
        return ToolResult.ok("second try ok")


def _registry_with(*tools: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    for t in tools:
        registry.register(t)
    return registry


def _make_engine(ctx, provider, registry, limits=None, memory_provider=None,
                 approval_service=None, approval_policy=None):
    limits = limits or RuntimeLimits(max_steps=10, model_timeout_seconds=5, tool_timeout_seconds=5)
    executor = ToolExecutor(registry=registry, default_timeout_seconds=5)
    return AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        memory_provider=memory_provider or ctx.memory_provider,
        memory_service=ctx.memory_service,
        approval_service=approval_service if approval_service is not None else getattr(ctx, "approval_service", None),
        approval_policy=approval_policy,
        telemetry_service=ctx.telemetry_service,
        limits=limits,
    )


def _types(events: list[TelemetryEvent]) -> list[str]:
    return [e.event_type.value for e in events]


# ---------------------------------------------------------------------------
# §35 — core acceptance: ordered timeline + correct metrics
# ---------------------------------------------------------------------------


async def test_core_timeline_and_metrics(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    memory = MockMemoryProvider(
        retrieval_items=[],
    )
    provider = MockModelProvider([
        make_tool_response("calculator", {"expression": "6*7"}),
        make_finish_response("42"),
    ])
    from app.tools.builtin.calculator import CalculatorTool

    engine = _make_engine(
        ctx, provider, _registry_with(CalculatorTool()), memory_provider=memory,
    )
    task = ctx.task_service.create(goal="compute 6*7")
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status.value == "completed"

    events = ctx.telemetry_service.list_by_run(result.run_id)
    types = _types(events)

    # Every event belongs to this run/task and is causally ordered.
    assert all(e.run_id == result.run_id for e in events)
    assert all(e.task_id == task.id for e in events)
    seqs = [e.sequence for e in events]
    assert seqs == sorted(seqs)

    # Lifecycle + operational events present in causal order.
    assert types[0] == "RUN_STARTED"
    assert "RUN_COMPLETED" in types
    assert "MEMORY_RETRIEVAL_COMPLETED" in types
    assert "MODEL_CALL_COMPLETED" in types
    assert "TOOL_CALL_COMPLETED" in types
    assert "MEMORY_WRITE_COMPLETED" in types

    # Ordering constraints.
    assert types.index("RUN_COMPLETED") < types.index("MEMORY_WRITE_COMPLETED")
    first_model = types.index("MODEL_CALL_COMPLETED")
    tool_idx = types.index("TOOL_CALL_COMPLETED")
    assert first_model < tool_idx < types.index("MODEL_CALL_COMPLETED", tool_idx)

    metrics = compute_run_metrics(events)
    assert metrics.model_call_count == 2
    assert metrics.tool_call_count == 1
    assert metrics.tool_retry_count == 0
    assert metrics.memory_retrieval_count == 1
    assert metrics.memory_write_count == 1
    assert metrics.approval_request_count == 0
    assert metrics.step_count == 2
    assert metrics.error_count == 0
    assert metrics.duration_ms >= 0.0
    assert metrics.cost is None

    # Mock provider reports no usage → tokens explicitly unknown.
    assert metrics.input_tokens is None
    assert metrics.total_tokens is None
    assert metrics.token_usage_complete is False


# ---------------------------------------------------------------------------
# §36 — retry telemetry: logical calls vs attempts
# ---------------------------------------------------------------------------


async def test_retry_telemetry_counts(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    flaky = FlakyWithPolicy()
    provider = MockModelProvider([
        make_tool_response("flaky_tool"),
        make_finish_response("done"),
    ])
    engine = _make_engine(ctx, provider, _registry_with(flaky))
    task = ctx.task_service.create(goal="use flaky")
    await engine.run(task_id=task.id, goal=task.goal)

    events = ctx.telemetry_service.list_by_run(task.id and ctx.run_service.list_runs_for_task(task.id)[0].id)
    types = _types(events)

    retries = [e for e in events if e.event_type is TelemetryEventType.TOOL_RETRY]
    completions = [e for e in events if e.event_type is TelemetryEventType.TOOL_CALL_COMPLETED]

    assert len(retries) == 1
    assert len(completions) == 1
    assert retries[0].error_code == "TEMPORARY_FAILURE"
    assert retries[0].payload["attempt"] == 1
    assert retries[0].success is False

    completed = completions[0]
    assert completed.payload["attempt_count"] == 2
    assert completed.success is True

    metrics = compute_run_metrics(events)
    # Logical tool calls ≠ attempts: one model-issued action, two attempts.
    assert metrics.tool_call_count == 1
    assert metrics.tool_retry_count == 1


# ---------------------------------------------------------------------------
# §37 — approval pause/approve/resume timeline order
# ---------------------------------------------------------------------------


class ApprovalTool(BaseTool):
    def __init__(self):
        self.calls = 0

    @property
    def name(self):
        return "write_workspace_note"

    @property
    def description(self):
        return "requires approval"

    @property
    def requires_approval(self):
        return True

    @property
    def risk_level(self):
        return ToolRisks.MEDIUM

    async def execute(self, arguments: dict) -> ToolResult:
        self.calls += 1
        return ToolResult.ok("wrote")

    @property
    def schema(self):
        from app.models.base import ToolSchema

        return ToolSchema(name=self.name, description=self.description,
                          parameters={"type": "object", "properties": {}, "required": []})


async def test_approval_timeline_order(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = ApprovalTool()
    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "t.txt"}),
    ])
    engine1 = _make_engine(ctx, provider1, _registry_with(tool))
    task = ctx.task_service.create(goal="approved write")
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    assert paused.status.value == "waiting_for_approval"

    provider2 = MockModelProvider([make_finish_response("finished")])
    engine2 = _make_engine(ctx, provider2, _registry_with(tool))
    await engine2.approve(paused.approval_request_id)

    run_id = paused.run_id
    events = ctx.telemetry_service.list_by_run(run_id)
    types = _types(events)

    # Exact required subsequence, correctly ordered (§37).
    i_requested = types.index("APPROVAL_REQUESTED")
    i_paused = types.index("RUN_PAUSED")
    i_approved = types.index("APPROVAL_APPROVED")
    i_resumed = types.index("RUN_RESUMED")
    i_tool_done = types.index("TOOL_CALL_COMPLETED")
    i_completed = types.index("RUN_COMPLETED")
    assert i_requested < i_paused < i_approved < i_resumed < i_tool_done < i_completed

    requested = events[i_requested]
    assert requested.payload["tool_name"] == "write_workspace_note"
    assert requested.payload["approval_id"] == paused.approval_request_id

    approved = events[i_approved]
    assert approved.success is True

    # Exactly one TOOL_CALL_COMPLETED (post-approval execution).
    assert types.count("TOOL_CALL_COMPLETED") == 1

    metrics = compute_run_metrics(events)
    assert metrics.approval_request_count == 1
    assert metrics.approval_approved_count == 1
    assert metrics.tool_call_count == 1


# ---------------------------------------------------------------------------
# §38 — human denial telemetry: no tool completion for denied action
# ---------------------------------------------------------------------------


async def test_denial_timeline(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    tool = ApprovalTool()
    provider1 = MockModelProvider([
        make_tool_response("write_workspace_note", {"path": "d.txt"}),
    ])
    engine1 = _make_engine(ctx, provider1, _registry_with(tool))
    task = ctx.task_service.create(goal="denied write")
    paused = await engine1.run(task_id=task.id, goal=task.goal)

    provider2 = MockModelProvider([make_finish_response("refused")])
    engine2 = _make_engine(ctx, provider2, _registry_with(tool))
    await engine2.deny(paused.approval_request_id)

    events = ctx.telemetry_service.list_by_run(paused.run_id)
    types = _types(events)

    assert "APPROVAL_REQUESTED" in types
    assert "APPROVAL_DENIED" in types
    assert "RUN_PAUSED" in types
    assert "RUN_RESUMED" in types
    assert "RUN_COMPLETED" in types
    # The denied action never executed.
    assert "TOOL_CALL_COMPLETED" not in types
    assert "TOOL_CALL_FAILED" not in types

    i_requested = types.index("APPROVAL_REQUESTED")
    i_paused = types.index("RUN_PAUSED")
    i_denied = types.index("APPROVAL_DENIED")
    i_resumed = types.index("RUN_RESUMED")
    assert i_requested < i_paused < i_denied < i_resumed

    denied_event = events[i_denied]
    assert denied_event.success is False

    metrics = compute_run_metrics(events)
    assert metrics.tool_call_count == 0
    assert metrics.error_count >= 1  # denial counts as an error-class event


# ---------------------------------------------------------------------------
# Policy denial (POLICY_DENIED visible)
# ---------------------------------------------------------------------------


class DenyAllPolicy:
    kind = "deny_all"

    async def evaluate(self, *, tool_name, arguments, context):
        from app.approvals.models import ApprovalPolicyResult, PolicyOutcome

        return ApprovalPolicyResult(
            outcome=PolicyOutcome.DENY,
            reason=f"{tool_name} forbidden by test policy",
            tool_name=tool_name,
            arguments=arguments,
            policy_name=self.kind,
        )


async def test_policy_denial_telemetry(tmp_path: Path) -> None:
    from app.tools.builtin.calculator import CalculatorTool

    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    provider = MockModelProvider([
        make_tool_response("calculator", {"expression": "1+1"}),
        make_finish_response("ok anyway"),
    ])
    engine = _make_engine(
        ctx, provider, _registry_with(CalculatorTool()),
        approval_policy=DenyAllPolicy(),
    )
    task = ctx.task_service.create(goal="calc")
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status.value == "completed"

    events = ctx.telemetry_service.list_by_run(result.run_id)
    types = _types(events)
    assert "POLICY_DENIED" in types
    assert "TOOL_CALL_COMPLETED" not in types

    policy_event = next(e for e in events if e.event_type is TelemetryEventType.POLICY_DENIED)
    assert policy_event.success is False
    assert policy_event.error_code == "APPROVAL_DENIED"


# ---------------------------------------------------------------------------
# §39 — memory retrieval failure does not fail a successful run
# ---------------------------------------------------------------------------


async def test_memory_failure_does_not_fail_run(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    memory = MockMemoryProvider(retrieval_items=[], raise_on_retrieve=RuntimeError("munin down"))
    provider = MockModelProvider([make_finish_response("done")])
    engine = _make_engine(ctx, provider, _registry_with(), memory_provider=memory)
    task = ctx.task_service.create(goal="with broken munin")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status.value == "completed"
    events = ctx.telemetry_service.list_by_run(result.run_id)
    types = _types(events)
    assert "MEMORY_RETRIEVAL_FAILED" in types
    assert "MEMORY_WRITE_COMPLETED" in types
    failed = next(e for e in events if e.event_type is TelemetryEventType.MEMORY_RETRIEVAL_FAILED)
    assert failed.success is False
    assert "munin down" in (failed.payload.get("error_message") or "")

    metrics = compute_run_metrics(events)
    assert metrics.memory_retrieval_count == 1
    assert metrics.error_count >= 1


# ---------------------------------------------------------------------------
# §40 — model failure telemetry
# ---------------------------------------------------------------------------


async def test_model_failure_telemetry(tmp_path: Path) -> None:
    from app.models.openai_compatible import ProviderError

    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    provider = MockModelProvider([ProviderError("model is down", status_code=503)])
    engine = _make_engine(ctx, provider, _registry_with())
    task = ctx.task_service.create(goal="doomed")
    result = await engine.run(task_id=task.id, goal=task.goal)
    assert result.status.value == "failed"

    events = ctx.telemetry_service.list_by_run(result.run_id)
    types = _types(events)
    assert "MODEL_CALL_STARTED" in types
    assert "MODEL_CALL_FAILED" in types
    assert types[-1] == "RUN_FAILED"

    failed_model = next(e for e in events if e.event_type is TelemetryEventType.MODEL_CALL_FAILED)
    assert failed_model.success is False
    assert failed_model.error_code == "PROVIDER_ERROR"
    assert failed_model.step_number == 1

    metrics = compute_run_metrics(events)
    assert metrics.error_count >= 1
    assert metrics.model_call_count == 1  # FAILED still counts as a call


# ---------------------------------------------------------------------------
# §17/§41 — restart continuity: one ordered timeline across processes
# ---------------------------------------------------------------------------


async def test_restart_timeline_continuity(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    workspace = tmp_path
    (workspace / "alpha.txt").write_text("The project generated 42 records.\n", encoding="utf-8")
    (workspace / "beta.txt").write_text("The experiment generated 187 records.\n", encoding="utf-8")

    # ---- Phase 1: three steps then simulated crash ----
    ctx1 = build_app_context(url)
    from app.tools.builtin.calculator import CalculatorTool
    from app.tools.builtin.list_files import ListFilesTool
    from app.tools.builtin.read_file import ReadFileTool

    registry = _registry_with(CalculatorTool(), ListFilesTool(workspace_path=workspace),
                              ReadFileTool(workspace_path=workspace))
    provider1 = MockModelProvider([
        make_tool_response("list_files"),
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_tool_response("read_file", {"path": "beta.txt"}),
    ])
    engine1 = _make_engine(
        ctx1, provider1, registry,
        RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5,
                      stop_after_steps=3),
    )
    task = ctx1.task_service.create(goal="find largest number")
    with pytest.raises(KeyboardInterrupt):
        await engine1.run(task_id=task.id, goal=task.goal)

    run_id = ctx1.run_service.list_runs_for_task(task.id)[0].id
    phase1_types = _types(ctx1.telemetry_service.list_by_run(run_id))
    # No fake RUN_FAILED for a simulated interruption (§18).
    assert "RUN_FAILED" not in phase1_types
    del ctx1, engine1, provider1

    # ---- Phase 2: brand-new process, resume to completion ----
    ctx2 = build_app_context(url)
    registry2 = _registry_with(CalculatorTool(), ListFilesTool(workspace_path=workspace),
                               ReadFileTool(workspace_path=workspace))
    provider2 = MockModelProvider([make_finish_response("alpha has 42")])
    engine2 = _make_engine(
        ctx2, provider2, registry2,
        RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    result = await engine2.resume(run_id)
    assert result.status.value == "completed"

    events = ctx2.telemetry_service.list_by_run(run_id)
    types = _types(events)

    # One coherent timeline: started … resumed … completed, strictly ordered.
    seqs = [e.sequence for e in events]
    assert seqs == sorted(seqs)
    assert types[0] == "RUN_STARTED"
    assert types.count("RUN_STARTED") == 1
    assert "RUN_RESUMED" in types
    assert types.count("RUN_RESUMED") == 1
    # Completion is recorded when FINISH happens; the memory write follows.
    assert types.index("RUN_COMPLETED") < types.index("MEMORY_WRITE_COMPLETED")
    assert types.index("RUN_RESUMED") < types.index("RUN_COMPLETED")

    # Events from both phases present in one stream (same run_id everywhere).
    assert all(e.run_id == run_id for e in events)
    # 3 tool calls before the crash; resume only produced a FINISH.
    assert types.count("TOOL_CALL_COMPLETED") == 3
    metrics = compute_run_metrics(events)
    assert metrics.model_call_count == 4  # 3 pre-crash + 1 post-resume
    assert metrics.step_count == 4
    assert metrics.memory_write_count == 1


# ---------------------------------------------------------------------------
# §19 — approval restart continuity keeps timeline order
# ---------------------------------------------------------------------------


async def test_approval_restart_timeline(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx1 = build_app_context(url)
    tool1 = ApprovalTool()
    provider1 = MockModelProvider([make_tool_response("write_workspace_note", {"path": "r.txt"})])
    engine1 = _make_engine(ctx1, provider1, _registry_with(tool1))
    task = ctx1.task_service.create(goal="restart approval")
    paused = await engine1.run(task_id=task.id, goal=task.goal)
    del ctx1, engine1, provider1

    ctx2 = build_app_context(url)
    tool2 = ApprovalTool()
    provider2 = MockModelProvider([make_finish_response("done after restart")])
    engine2 = _make_engine(ctx2, provider2, _registry_with(tool2))
    final = await engine2.approve(paused.approval_request_id)
    assert final.status.value == "completed"

    events = ctx2.telemetry_service.list_by_run(paused.run_id)
    types = _types(events)
    order_keys = ["RUN_STARTED", "APPROVAL_REQUESTED", "RUN_PAUSED",
                  "APPROVAL_APPROVED", "RUN_RESUMED", "TOOL_CALL_COMPLETED", "RUN_COMPLETED"]
    positions = [types.index(k) for k in order_keys]
    assert positions == sorted(positions)

    seqs = [e.sequence for e in events]
    assert seqs == sorted(seqs)


# ---------------------------------------------------------------------------
# §34 — recursive secret redaction (unit level)
# ---------------------------------------------------------------------------


def test_redact_recursive_and_case_insensitive() -> None:
    source = {
        "Authorization": "Bearer abc",
        "api_key": "secret",
        "nested": {
            "password": "hunter2",
            "SAFE": "keep me",
            "deeper": [{"session_token": "xyz"}, {"plain": "value"}],
        },
    }
    snapshot = {
        "Authorization": "Bearer abc",
        "api_key": "secret",
        "nested": {
            "password": "hunter2",
            "SAFE": "keep me",
            "deeper": [{"session_token": "xyz"}, {"plain": "value"}],
        },
    }
    out = redact(source)

    assert out["Authorization"] == REDACTED
    assert out["api_key"] == REDACTED
    assert out["nested"]["password"] == REDACTED
    assert out["nested"]["SAFE"] == "keep me"
    assert out["nested"]["deeper"][0]["session_token"] == REDACTED
    assert out["nested"]["deeper"][1]["plain"] == "value"

    # Source objects are never mutated.
    assert source == snapshot


def test_redact_matches_secret_concepts() -> None:
    payload = {
        "AUTHORIZATION": "x",      # case-insensitive
        "X-API-Key": "y",          # hyphenated api-key concept
        "refresh_token": "z",      # contains token
        "client_secret": "s",      # contains secret
        "cookies": {"a": 1},       # contains cookie
        "prompt_tokens": 12,       # LLM usage counter — explicitly safe
        "total_tokens": 99,        # LLM usage counter — explicitly safe
        "token_count_words": 7,    # not usage vocab → conservatively redacted
    }
    out = redact(payload)
    assert out["AUTHORIZATION"] == REDACTED
    assert out["X-API-Key"] == REDACTED
    assert out["refresh_token"] == REDACTED
    assert out["client_secret"] == REDACTED
    assert out["cookies"] == REDACTED
    assert out["prompt_tokens"] == 12
    assert out["total_tokens"] == 99
    assert out["token_count_words"] == REDACTED


def test_redacted_payload_persisted_through_service() -> None:
    repo = InMemoryTelemetryRepository()
    service = TelemetryService(repo)
    event = TelemetryEvent(
        task_id="t", run_id="r", event_type=TelemetryEventType.TOOL_CALL_COMPLETED,
        success=True,
        payload={
            "tool_name": "http_tool",
            "arguments": {"url": "https://example.com", "api_key": "sk-live-123"},
        },
    )
    service.record(event)

    stored = repo.get(event.id)
    assert stored.payload["arguments"]["api_key"] == REDACTED
    assert stored.payload["arguments"]["url"] == "https://example.com"


# ---------------------------------------------------------------------------
# §20/§21 — RunMetrics token semantics
# ---------------------------------------------------------------------------


def _model_completed(prompt=None, completion=None, total=None, step=1) -> TelemetryEvent:
    payload = {}
    if prompt is not None:
        payload.update({
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        })
    return TelemetryEvent(
        task_id="t", run_id="r", step_number=step,
        event_type=TelemetryEventType.MODEL_CALL_COMPLETED,
        success=True, duration_ms=10.0, payload=payload,
    )


def test_token_usage_complete_when_all_calls_report() -> None:
    repo = InMemoryTelemetryRepository()
    service = TelemetryService(repo)
    service.record(_model_completed(100, 10, 110, step=1))
    service.record(_model_completed(50, 20, 70, step=2))

    metrics = compute_run_metrics(service.list_by_run("r"))
    assert metrics.input_tokens == 150
    assert metrics.output_tokens == 30
    assert metrics.total_tokens == 180
    assert metrics.token_usage_complete is True
    assert metrics.model_latency_ms == 20.0


def test_partial_usage_is_never_presented_as_complete() -> None:
    repo = InMemoryTelemetryRepository()
    service = TelemetryService(repo)
    service.record(_model_completed(100, 10, 110, step=1))
    service.record(_model_completed(None, None, None, step=2))  # usage missing

    metrics = compute_run_metrics(service.list_by_run("r"))
    assert metrics.token_usage_complete is False
    # Partial sums must not silently imply complete accounting.
    assert metrics.input_tokens is None
    assert metrics.output_tokens is None
    assert metrics.total_tokens is None


def test_zero_model_calls_have_unknown_tokens() -> None:
    repo = InMemoryTelemetryRepository()
    service = TelemetryService(repo)
    service.record(TelemetryEvent(task_id="t", run_id="r",
                                  event_type=TelemetryEventType.RUN_STARTED, success=True))
    metrics = compute_run_metrics(service.list_by_run("r"))
    assert metrics.token_usage_complete is False
    assert metrics.input_tokens is None


def test_compute_metrics_empty_events_rejected() -> None:
    with pytest.raises(ValueError):
        compute_run_metrics([])


def test_metrics_defaults_documented_shape() -> None:
    m = RunMetrics(run_id="r", task_id="t")
    assert m.cost is None
    assert m.token_usage_complete is False
    assert m.error_count == 0
