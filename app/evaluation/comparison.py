"""Pure comparison of two persisted evaluation runs (M6).

No routing, no judgement — just transparent deltas between aggregate
metrics so two configurations/suites can be compared side by side.
"""

from __future__ import annotations

from typing import Any

from app.evaluation.metrics import EvaluationSummary  # noqa: F401 (re-export)


# Metrics compared, in display order. ``higher_is_better`` guides the sign
# convention of the reported delta.
_COMPARED_METRICS: list[tuple[str, bool]] = [
    ("success_rate", True),
    ("average_score", True),
    ("average_steps", False),
    ("average_latency_ms", False),
    ("p95_latency_ms", False),
    ("average_model_latency_ms", False),
    ("average_tool_latency_ms", False),
    ("average_total_tokens", False),
    ("invalid_tool_call_rate", False),
    ("retry_frequency", False),
]


def compare_evaluations(summary_a: EvaluationSummary, summary_b: EvaluationSummary) -> dict[str, Any]:
    """Compare two evaluation summaries.

    Returns::

        {
          "a": {"evaluation_run_id": ..., "suite_id": ...},
          "b": {...},
          "deltas": {
              metric: {"a": x, "b": y, "delta": ±(y-x), "direction": "better"|"worse"|"same"|None}
          }
        }

    ``delta`` is ``None`` when either side lacks the value (e.g. tokens not
    reported by the provider).
    """
    deltas: dict[str, Any] = {}
    for metric, higher_is_better in _COMPARED_METRICS:
        a = getattr(summary_a, metric)
        b = getattr(summary_b, metric)
        entry: dict[str, Any] = {"a": a, "b": b, "delta": None, "direction": None}
        if a is not None and b is not None:
            delta = b - a
            entry["delta"] = round(delta, 6)
            if delta == 0:
                entry["direction"] = "same"
            else:
                improved = delta > 0 if higher_is_better else delta < 0
                entry["direction"] = "better" if improved else "worse"
        deltas[metric] = entry
    return {
        "a": {
            "evaluation_run_id": summary_a.evaluation_run_id,
            "suite_id": summary_a.suite_id,
        },
        "b": {
            "evaluation_run_id": summary_b.evaluation_run_id,
            "suite_id": summary_b.suite_id,
        },
        "deltas": deltas,
    }
