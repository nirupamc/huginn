"""M6 — Agent Evaluation and Benchmarking.

Public surface:

* :mod:`app.evaluation.models`     — typed suite/case/criterion/result models
* :mod:`app.evaluation.suite`      — JSON suite loading + validation + hashing
* :mod:`app.evaluation.providers`  — deterministic scripted provider/memory fakes
* :mod:`app.evaluation.evaluators` — deterministic criteria evaluation with evidence
* :mod:`app.evaluation.metrics`    — aggregate EvaluationSummary / CaseReliability
* :mod:`app.evaluation.comparison` — pure comparison of two persisted evaluations
* :mod:`app.evaluation.store`      — repository protocol + in-memory implementation
* :mod:`app.evaluation.runner`     — EvaluationRunner (drives the normal runtime)

Design invariants:

* Evaluation always executes through the real ``AgentEngine`` runtime path;
  no benchmark-specific branches exist inside the engine.
* All behavioural metrics derive from M5 telemetry / RunMetrics — never from
  CLI text or model prose.
* Evaluators are deterministic: same persisted Run + same case definition
  produce an identical verdict.
"""

from app.evaluation.models import (  # noqa: F401
    CaseExecution,
    CaseReliability,
    CheckResult,
    CriterionType,
    EvaluationRunRecord,
    EvaluationStatus,
    ExecutionMode,
    ExpectedCriterion,
    FailureCategory,
    SuiteManifest,
)
