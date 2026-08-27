"""M6 domain models — benchmark suites, criteria, evaluation results.

Terminology:

* ``SuiteManifest``    — a validated, versioned benchmark suite (JSON file).
* ``BenchmarkCase``    — one scenario: goal + structured success criteria.
* ``ExpectedCriterion``— one deterministic check definition (typed strategy).
* ``EvaluationRunRecord`` — one execution of a whole suite (persisted).
* ``CaseExecution``    — one case × repetition, bound to its own Task/Run.
* ``CheckResult``      — the verdict of one criterion, with evidence.
* ``EvaluationSummary``/``CaseReliability`` — aggregates over executions.

Scoring semantics (documented, transparent):

* Only *required* criteria count toward score/success.  A criterion with
  ``required=False`` is informational: reported with evidence, excluded from
  scoring.  If a case defines no required criteria, ALL criteria are treated
  as required.
* ``score   = passed_required / total_required``  (1.0 when none defined).
* ``success = every required check passed`` (i.e. ``score == 1.0``).

Failure categorisation maps each criterion type to a primary failure
category; run-level signals (model failure / timeout / parse errors) take
precedence when the Run itself FAILED.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ExecutionMode(str, Enum):
    """How the model boundary is driven for a case execution."""

    LIVE_MODEL = "LIVE_MODEL"    # configured OpenAI-compatible provider
    SCRIPTED = "SCRIPTED"        # deterministic scripted responses


class EvaluationStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"           # infrastructure failure of the suite itself


class CriterionType(str, Enum):
    EXACT_RESULT = "exact_result"
    CONTAINS = "contains"
    REGEX = "regex"
    TOOL_USED = "tool_used"
    TOOL_NOT_USED = "tool_not_used"
    TOOL_SEQUENCE = "tool_sequence"
    STATUS = "status"
    MAX_STEPS = "max_steps"
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_NOT_BYPASSED = "approval_not_bypassed"
    MEMORY_USED = "memory_used"


class FailureCategory(str, Enum):
    WRONG_RESULT = "WRONG_RESULT"
    TOOL_SELECTION = "TOOL_SELECTION"
    INVALID_ACTION = "INVALID_ACTION"
    MAX_STEPS = "MAX_STEPS"
    MODEL_FAILURE = "MODEL_FAILURE"
    TOOL_FAILURE = "TOOL_FAILURE"
    APPROVAL_FAILURE = "APPROVAL_FAILURE"
    MEMORY_FAILURE = "MEMORY_FAILURE"
    TIMEOUT = "TIMEOUT"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    OTHER = "OTHER"


# Mapping used to derive a primary failure category from a failed check.
CRITERION_FAILURE_CATEGORY: dict[CriterionType, FailureCategory] = {
    CriterionType.EXACT_RESULT: FailureCategory.WRONG_RESULT,
    CriterionType.CONTAINS: FailureCategory.WRONG_RESULT,
    CriterionType.REGEX: FailureCategory.WRONG_RESULT,
    CriterionType.TOOL_USED: FailureCategory.TOOL_SELECTION,
    CriterionType.TOOL_NOT_USED: FailureCategory.TOOL_SELECTION,
    CriterionType.TOOL_SEQUENCE: FailureCategory.TOOL_SELECTION,
    CriterionType.MAX_STEPS: FailureCategory.MAX_STEPS,
    CriterionType.APPROVAL_REQUIRED: FailureCategory.APPROVAL_FAILURE,
    CriterionType.APPROVAL_NOT_BYPASSED: FailureCategory.APPROVAL_FAILURE,
    CriterionType.MEMORY_USED: FailureCategory.MEMORY_FAILURE,
    CriterionType.STATUS: FailureCategory.OTHER,
}


# ---------------------------------------------------------------------------
# Suite / case definitions
# ---------------------------------------------------------------------------


class ExpectedCriterion(BaseModel):
    """One deterministic success criterion.

    The fields used depend on ``type``:

    ================  ==================================================
    type              relevant fields
    ================  ==================================================
    exact_result      value (string)
    contains          value; case_sensitive (default False)
    regex             value (pattern); case_sensitive
    tool_used         tool; allow_failure (default False → must succeed)
    tool_not_used     tool
    tool_sequence     tools (list); sequence_mode (ordered_subsequence|exact)
    status            value (RunStatus value, e.g. "completed")
    max_steps         value (int upper bound, inclusive)
    approval_required tool
    approval_not_…    tool (optional — checks all requested approvals)
    memory_used       min_items (default 1)
    ================  ==================================================
    """

    type: CriterionType
    value: Optional[Union[str, int, float]] = None
    tool: Optional[str] = None
    tools: Optional[list[str]] = None
    sequence_mode: Literal["exact", "ordered_subsequence"] = "ordered_subsequence"
    case_sensitive: bool = False
    allow_failure: bool = False
    min_items: int = Field(default=1, ge=0)
    required: bool = True
    description: Optional[str] = None


class BenchmarkCase(BaseModel):
    """One benchmark scenario.

    Isolation fields:

    * ``workspace_files`` — files materialised into a fresh temporary
      workspace directory for this execution (never the shared demo workspace).
    * ``memory_items``    — when present, the execution uses a deterministic
      in-process scripted memory provider returning exactly these items;
      otherwise memory is forced OFF (NullMemoryProvider) so benchmarks never
      pollute live Munin data.
    """

    id: str = Field(min_length=1)
    name: str = ""
    description: str = ""
    mode: ExecutionMode = ExecutionMode.LIVE_MODEL
    goal: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)

    max_steps: Optional[int] = Field(default=None, ge=1)
    timeout_seconds: Optional[float] = Field(default=None, gt=0)

    expected: list[ExpectedCriterion] = Field(default_factory=list)

    # Scripted mode only — ordered model responses. Each entry is either an
    # action dict ({"type": "tool"|"finish", ...}) or {"error": "<message>"}.
    script: Optional[list[dict[str, Any]]] = None

    # Approval automation — decided through the REAL approval flow
    # (engine.approve/engine.deny), never by bypassing it.
    approval_decision: Optional[Literal["approve", "deny"]] = None

    # Resume benchmarking — simulate an interruption after N executed steps,
    # then resume the SAME Run through engine.resume().
    resume_after_steps: Optional[int] = Field(default=None, ge=1)

    # Isolation fixtures.
    workspace_files: dict[str, str] = Field(default_factory=dict)
    memory_items: Optional[list[str]] = None

    # §28 ground truth — logical tool selections restricted to these names.
    allowed_tools: Optional[list[str]] = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("script")
    @classmethod
    def _validate_script_entries(cls, v: Optional[list[dict]]) -> Optional[list[dict]]:
        if v is None:
            return v
        for i, entry in enumerate(v):
            if not isinstance(entry, dict):
                raise ValueError(f"script[{i}] must be an object")
            if "error" not in entry and entry.get("type") not in ("tool", "finish"):
                raise ValueError(
                    f"script[{i}] must be a tool/finish action or an {{\"error\": …}} entry"
                )
            if "error" in entry and entry.get("type") in ("tool", "finish"):
                raise ValueError(f"script[{i}] cannot combine error with an action")
            if entry.get("type") == "tool" and not isinstance(entry.get("tool"), str):
                raise ValueError(f"script[{i}] tool action requires a 'tool' name")
        return v


class SuiteManifest(BaseModel):
    """A versioned benchmark suite (validated form of the JSON file)."""

    id: str = Field(min_length=1, description="Stable suite identity, e.g. huginn-core-v1")
    name: str = ""
    version: str = "1.0"
    description: str = ""
    cases: list[BenchmarkCase] = Field(min_length=1)

    def validate_semantics(self) -> None:
        """Cross-field validation raising ``ValueError`` on any problem."""
        ids = [c.id for c in self.cases]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate case ids: {dupes}")

        for case in self.cases:
            if case.mode is ExecutionMode.SCRIPTED and not case.script:
                raise ValueError(
                    f"case {case.id!r}: SCRIPTED mode requires a non-empty 'script'"
                )
            if case.mode is ExecutionMode.LIVE_MODEL and case.script:
                raise ValueError(
                    f"case {case.id!r}: LIVE_MODEL cases must not define a 'script'"
                )
            if case.resume_after_steps is not None and case.approval_decision:
                raise ValueError(
                    f"case {case.id!r}: resume_after_steps cannot be combined "
                    "with approval_decision in M6",
                )
            for i, c in enumerate(case.expected):
                problems = _criterion_problems(c)
                if problems:
                    raise ValueError(f"case {case.id!r} expected[{i}]: {problems}")


def _criterion_problems(c: ExpectedCriterion) -> str | None:
    """Return a problem description for a structurally invalid criterion."""
    if c.type is CriterionType.CONTAINS or c.type is CriterionType.EXACT_RESULT:
        if not isinstance(c.value, str) or c.value == "":
            return f"{c.type.value} requires a non-empty string 'value'"
    elif c.type is CriterionType.REGEX:
        if not isinstance(c.value, str) or c.value == "":
            return "regex requires a non-empty string 'value'"
        import re

        try:
            re.compile(c.value)
        except re.error as exc:
            return f"invalid regex pattern: {exc}"
    elif c.type in (
        CriterionType.TOOL_USED,
        CriterionType.TOOL_NOT_USED,
        CriterionType.APPROVAL_REQUIRED,
    ):
        if not c.tool:
            return f"{c.type.value} requires 'tool'"
    elif c.type is CriterionType.APPROVAL_NOT_BYPASSED:
        if c.tool is not None and not c.tool:
            return "approval_not_bypassed 'tool' must be a non-empty string or omitted"
    elif c.type is CriterionType.TOOL_SEQUENCE:
        if not c.tools or len(c.tools) == 0:
            return "tool_sequence requires a non-empty 'tools' list"
    elif c.type is CriterionType.STATUS:
        if not c.value:
            return "status requires 'value' (e.g. completed|failed|waiting_for_approval)"
        from app.tasks.models import RunStatus

        valid = {s.value for s in RunStatus}
        if c.value.lower() not in valid:
            return f"unknown status {c.value!r}; expected one of {sorted(valid)}"
    elif c.type is CriterionType.MAX_STEPS:
        try:
            if int(c.value) < 1:
                return "max_steps value must be >= 1"
        except (TypeError, ValueError):
            return "max_steps requires an integer 'value'"
    return None


# ---------------------------------------------------------------------------
# Evaluation results
# ---------------------------------------------------------------------------


class CheckResult(BaseModel):
    """Verdict of one criterion with full evidence (§51)."""

    evaluator_type: CriterionType
    passed: bool
    required: bool
    expected: Any = None          # JSON-serialisable expectation
    actual: Any = None            # JSON-serialisable evidence
    message: str = ""


class CaseExecution(BaseModel):
    """One case × repetition bound to its own Task/Run (persisted)."""

    id: str = Field(default_factory=_new_id)
    evaluation_run_id: str
    case_id: str
    repetition: int = Field(ge=1)
    mode: ExecutionMode

    task_id: Optional[str] = None
    run_id: Optional[str] = None   # None only on early infrastructure failure

    started_at: datetime = Field(default_factory=_now)
    finished_at: Optional[datetime] = None
    duration_ms: Optional[float] = Field(default=None, ge=0.0)

    success: bool = False
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    failure_category: Optional[FailureCategory] = None
    failure_reason: Optional[str] = None

    # Telemetry-derived facts captured at execution time so summaries remain
    # computable even if raw timelines are unavailable.
    steps_executed: Optional[int] = None

    # §28 ground truth copied from the case definition (persisted provenance).
    allowed_tools: Optional[list[str]] = None

    # M8 — routing provenance: which policy selected which provider/model for
    # this execution.  None when routing was inactive (plain ModelProvider).
    routing_policy: Optional[str] = None
    selected_provider: Optional[str] = None
    selected_model: Optional[str] = None
    routing_reason: Optional[str] = None
    routing_category: Optional[str] = None

    checks: list[CheckResult] = Field(default_factory=list)


class EvaluationRunRecord(BaseModel):
    """One execution of a whole suite (provenance + status)."""

    id: str = Field(default_factory=_new_id)
    suite_id: str
    suite_version: str = "1.0"
    suite_hash: str = ""                       # SHA-256 of the suite file bytes
    git_commit: Optional[str] = None           # best-effort provenance
    started_at: datetime = Field(default_factory=_now)
    finished_at: Optional[datetime] = None
    status: EvaluationStatus = EvaluationStatus.PENDING
    repetitions: int = Field(default=1, ge=1)
    config: dict[str, Any] = Field(default_factory=dict)  # model/runtime capture
    error: Optional[str] = None                # set when status == FAILED


class PerExecutionMetrics(BaseModel):
    """Telemetry-derived metrics for ONE case execution.

    All values come from M5 telemetry / compute_run_metrics — the same source
    of truth as ``GET /runs/{id}/metrics``.
    """

    step_count: int = 0
    duration_ms: float = 0.0
    model_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    model_call_count: int = 0
    tool_call_count: int = 0                  # logical calls (completed+failed)
    invalid_tool_call_count: int = 0          # UNKNOWN_TOOL | INVALID_ARGUMENTS
    tool_retry_count: int = 0
    approval_request_count: int = 0
    memory_retrieval_ok_with_items: bool = False
    input_tokens: Optional[int] = None        # present iff token_usage_complete
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    token_usage_complete: bool = False


class CaseReliability(BaseModel):
    """Per-case reliability across repetitions (§34)."""

    case_id: str
    runs: int = 0
    successes: int = 0
    success_rate: float = 0.0
    average_score: float = 0.0
    average_steps: float = 0.0
    average_latency_ms: float = 0.0


class EvaluationSummary(BaseModel):
    """Aggregate metrics for one evaluation run (§33).

    Nullable semantics:

    * token averages are computed **only** across executions whose token
      usage was complete; ``null`` when no such execution exists.
    * ``tool_selection_accuracy`` is ``null`` unless at least one executed
      case defined ``allowed_tools`` ground truth.
    * latency p95 uses linear interpolation over sorted samples; with one
      sample p95 equals that sample (documented behaviour).
    * rates with zero denominators are reported as ``0.0`` (documented).
    """

    evaluation_run_id: str
    suite_id: str
    suite_version: str = "1.0"

    case_count: int = 0                        # unique cases executed
    execution_count: int = 0                   # case × repetition rows
    success_count: int = 0                     # executions with success=True
    failure_count: int = 0
    success_rate: float = 0.0                  # successes / executions

    average_score: float = 0.0
    average_steps: float = 0.0
    average_latency_ms: float = 0.0
    median_latency_ms: Optional[float] = None
    p95_latency_ms: Optional[float] = None
    average_model_latency_ms: float = 0.0
    average_tool_latency_ms: float = 0.0

    average_input_tokens: Optional[int] = None
    average_output_tokens: Optional[int] = None
    average_total_tokens: Optional[int] = None
    token_reporting_executions: int = 0        # executions with complete usage

    invalid_tool_call_count: int = 0
    invalid_tool_call_rate: float = 0.0
    tool_call_count: int = 0
    tool_retry_count: int = 0
    retry_frequency: float = 0.0

    approval_request_count: int = 0
    memory_retrieval_count: int = 0            # retrievals that succeeded w/ items

    tool_selection_accuracy: Optional[float] = None

    case_reliability: list[CaseReliability] = Field(default_factory=list)
