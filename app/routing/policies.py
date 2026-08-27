"""M8 — routing policies.

A policy is a deterministic, explainable function from :class:`RoutingContext`
+ :class:`ModelProviderRegistry` to a :class:`RoutingDecision`.  No policy
invokes the model.  All selection is transparent: the decision carries
``candidate_scores`` and a ``reason``.

Policies share one constraint step (privacy + capability filtering) so behaviour
is consistent.  Benchmark-aware routing additionally ranks candidates by a
transparent score and falls back to the configured default when evidence is
insufficient.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

from app.routing.errors import (
    ModelCapabilityError,
    NoAvailableModelError,
    RoutingConfigurationError,
)
from app.routing.models import (
    BenchmarkSummary,
    CandidateScore,
    ModelProviderConfig,
    RoutingContext,
    RoutingDecision,
)
from app.routing.registry import ModelProviderRegistry

MIN_SAMPLES = 3  # minimum evidence sample count for benchmark-aware routing


@runtime_checkable
class ModelRouter(Protocol):
    """Contract every routing policy satisfies."""

    async def select(
        self, context: RoutingContext, registry: ModelProviderRegistry
    ) -> RoutingDecision:
        ...


@runtime_checkable
class BenchmarkEvidenceSource(Protocol):
    """Supplies persisted M6 evaluation evidence to the benchmark-aware router."""

    def get_routing_evidence(
        self, provider_name: str, model_name: str, category: str | None
    ) -> Optional[BenchmarkSummary]:
        ...

    def list_categories(self, provider_name: str, model_name: str) -> list[str]:
        """Categories with persisted evidence for this provider/model.

        Returns ``[]`` when the source has no evidence at all.  Used when the
        routing context does not name a category — the router then scores
        across every category with evidence rather than refusing to route.
        """
        return []


def _aggregate_across_categories(
    evidence: BenchmarkEvidenceSource,
    provider_name: str,
    model_name: str,
    min_samples: int,
) -> tuple[Optional[BenchmarkSummary], list[str]]:
    """Best category-level evidence for one provider/model.

    Returns ``(summary, categories)`` where ``summary`` is the evidence for
    the category with the *most samples* (ties broken by name) and
    ``categories`` is the list of categories that had evidence.  Returns
    ``(None, [])`` when the source has no evidence at all.
    """
    categories = evidence.list_categories(provider_name, model_name)
    if not categories:
        ev = evidence.get_routing_evidence(provider_name, model_name, None)
        if ev is None or ev.sample_count < min_samples:
            return None, []
        return ev, []
    best: Optional[BenchmarkSummary] = None
    best_cat: Optional[str] = None
    for cat in categories:
        ev = evidence.get_routing_evidence(provider_name, model_name, cat)
        if ev is None or ev.sample_count < min_samples:
            continue
        if best is None or ev.sample_count > best.sample_count or (
            ev.sample_count == best.sample_count and cat < (best_cat or "")
        ):
            best = ev
            best_cat = cat
    if best is None:
        return None, categories
    return best, categories


# ---------------------------------------------------------------------------
# Shared constraint evaluation
# ---------------------------------------------------------------------------


def _apply_constraints(
    context: RoutingContext, registry: ModelProviderRegistry
) -> tuple[list[str], dict[str, str]]:
    """Return (candidate names, exclusion reasons) after privacy + capability.

    A provider is excluded when:
      * it is disabled or marked unavailable
      * privacy requirement is local_only but the provider is not local
      * it lacks a required capability (tools / structured actions)
    """
    exclusions: dict[str, str] = {}
    candidates: list[str] = []
    for name in registry.list_enabled():
        if not registry.is_available(name):
            exclusions[name] = "provider unavailable"
            continue
        cfg = registry.get_config(name)
        if context.privacy_requirement == "local_only" and cfg.privacy.value != "local":
            exclusions[name] = "excluded by local_only privacy requirement"
            continue
        if context.requires_tools and not cfg.capabilities.supports_tools:
            exclusions[name] = "excludes: does not support tools"
            continue
        if (
            context.requires_mcp or context.approval_sensitive
        ) and not cfg.capabilities.supports_structured_actions:
            exclusions[name] = "excludes: does not support structured actions"
            continue
        candidates.append(name)
    return candidates, exclusions


def _default_name(registry: ModelProviderRegistry) -> str:
    default = registry.get_default()
    if default is None:
        raise RoutingConfigurationError("no default provider configured")
    return default


def _decide(
    policy: str,
    chosen: str,
    registry: ModelProviderRegistry,
    context: RoutingContext,
    candidates: list[str],
    exclusions: dict[str, str],
    reason: str,
    metadata: dict[str, Any] | None = None,
) -> RoutingDecision:
    scores = [
        CandidateScore(
            provider_name=n,
            model_name=registry.get_config(n).model,
            score=1.0 if n == chosen else 0.0,
            available=n in candidates or n not in exclusions,
            excluded_reason=exclusions.get(n),
        )
        for n in registry.names()
    ]
    return RoutingDecision(
        provider_name=chosen,
        model_name=registry.get_config(chosen).model,
        policy=policy,
        reason=reason,
        candidate_scores=scores,
        metadata={
            "candidates": candidates,
            "privacy_requirement": context.privacy_requirement,
            **(metadata or {}),
        },
    )


# ---------------------------------------------------------------------------
# StaticRouter — preserves current (M7) behaviour
# ---------------------------------------------------------------------------


class StaticRouter:
    """Always selects the configured default provider.

    This is the safest, most predictable policy and the default.  It preserves
    the pre-M8 behaviour of "one model, selected up front".
    """

    async def select(
        self, context: RoutingContext, registry: ModelProviderRegistry
    ) -> RoutingDecision:
        candidates, exclusions = _apply_constraints(context, registry)
        default = _default_name(registry)
        if default not in candidates:
            why = exclusions.get(default, "default provider not available")
            raise NoAvailableModelError(
                f"static default provider {default!r} unavailable: {why}"
            )
        return _decide(
            "static", default, registry, context, candidates, exclusions,
            reason="static policy selects the configured default provider",
        )


# ---------------------------------------------------------------------------
# TagBasedRouter — privacy / capability / tag driven
# ---------------------------------------------------------------------------


def _pick_by_tags(
    context: RoutingContext, registry: ModelProviderRegistry, candidates: list[str]
) -> Optional[str]:
    """Deterministic preference order for tag-based selection."""
    cfgs = {n: registry.get_config(n) for n in candidates}

    # High-complexity / reasoning tasks prefer a 'reasoning' tagged provider.
    if context.estimated_complexity == "high" or "reasoning" in context.task_tags:
        reasoning = [n for n, c in cfgs.items() if "reasoning" in c.tags]
        if reasoning:
            return reasoning[0]

    # Low-latency preference: explicit flag or 'fast' / 'simple' tags.
    if context.preferred_low_latency or any(
        t in context.task_tags for t in ("fast", "simple")
    ):
        fast = [n for n, c in cfgs.items() if "fast" in c.tags]
        if fast:
            # Among fast-tagged, prefer the lowest expected latency.
            return min(
                fast,
                key=lambda n: cfgs[n].expected_latency_ms
                if cfgs[n].expected_latency_ms is not None
                else float("inf"),
            )
        # No fast tag: prefer lowest expected latency among candidates.
        timed = [n for n in candidates if cfgs[n].expected_latency_ms is not None]
        if timed:
            return min(timed, key=lambda n: cfgs[n].expected_latency_ms)  # type: ignore[arg-type]

    return None


class TagBasedRouter:
    """Deterministic tag / privacy / capability based routing."""

    async def select(
        self, context: RoutingContext, registry: ModelProviderRegistry
    ) -> RoutingDecision:
        candidates, exclusions = _apply_constraints(context, registry)
        if not candidates:
            raise ModelCapabilityError(
                "no provider satisfies the routing constraints: "
                + "; ".join(f"{k}={v}" for k, v in exclusions.items())
            )

        picked = _pick_by_tags(context, registry, candidates)
        if picked is not None:
            reason = "tag-based policy selected provider by tags/capabilities"
            return _decide(
                "tag_based", picked, registry, context, candidates, exclusions, reason,
                metadata={"selection_basis": "tags"},
            )

        # No specific tag matched — fall back to the default provider.
        default = _default_name(registry)
        if default in candidates:
            return _decide(
                "tag_based", default, registry, context, candidates, exclusions,
                reason="tag-based policy fell back to configured default (no tag match)",
                metadata={"selection_basis": "default_fallback"},
            )
        raise NoAvailableModelError(
            f"tag-based routing could not select a provider (default {default!r} excluded)"
        )


# ---------------------------------------------------------------------------
# BenchmarkAwareRouter — evidence-ranked
# ---------------------------------------------------------------------------


def _score(evidence: BenchmarkSummary) -> tuple[float, dict[str, float]]:
    """Transparent score = success - invalid-action penalty - latency penalty."""
    success = evidence.success_rate
    invalid_penalty = 0.5 * evidence.invalid_action_rate
    latency_penalty = (
        (evidence.avg_latency_ms / 1000.0) * 0.02 if evidence.avg_latency_ms else 0.0
    )
    score = success - invalid_penalty - latency_penalty
    return score, {
        "success_rate": success,
        "invalid_action_penalty": round(invalid_penalty, 4),
        "latency_penalty": round(latency_penalty, 4),
    }


class BenchmarkAwareRouter:
    """Ranks providers using persisted M6 evaluation evidence.

    Only providers with at least ``MIN_SAMPLES`` of evidence for the task
    category are scored; the rest are excluded.  If no candidate has sufficient
    evidence, the policy falls back to the configured default (static) — it
    never routes on a single noisy run.

    When the routing context does not name a ``task_category`` the router
    aggregates evidence across every category with data for that provider and
    scores on the category with the most samples (ties broken by name).  This
    keeps the router usable from a plain CLI preview while remaining
    deterministic.
    """

    def __init__(self, evidence: BenchmarkEvidenceSource, min_samples: int = MIN_SAMPLES) -> None:
        self._evidence = evidence
        self._min_samples = min_samples

    def _evidence_for(self, name: str, cfg: ModelProviderConfig, context: RoutingContext):
        """Return ``(BenchmarkSummary | None, list[str], str | None)``.

        The third element is the effective category used (``None`` when the
        router aggregated across categories).
        """
        category = context.task_category
        if category:
            ev = self._evidence.get_routing_evidence(
                provider_name=name, model_name=cfg.model, category=category
            )
            return ev, [category] if ev else [], category
        # No category named → aggregate across all categories with evidence.
        return _aggregate_across_categories(
            self._evidence, provider_name=name, model_name=cfg.model,
            min_samples=self._min_samples,
        )

    async def select(
        self, context: RoutingContext, registry: ModelProviderRegistry
    ) -> RoutingDecision:
        candidates, exclusions = _apply_constraints(context, registry)
        if not candidates:
            raise ModelCapabilityError(
                "no provider satisfies the routing constraints: "
                + "; ".join(f"{k}={v}" for k, v in exclusions.items())
            )

        scored: list[tuple[str, float, dict[str, float], BenchmarkSummary, list[str], str | None]] = []
        insufficient: list[str] = []
        for name in candidates:
            cfg = registry.get_config(name)
            ev, categories, effective_category = self._evidence_for(name, cfg, context)
            if ev is None or ev.sample_count < self._min_samples:
                insufficient.append(name)
                continue
            score, components = _score(ev)
            scored.append((name, score, components, ev, categories, effective_category))

        if not scored:
            # Insufficient evidence across the board → fall back to default.
            default = _default_name(registry)
            if default not in candidates:
                raise NoAvailableModelError(
                    "benchmark-aware routing has insufficient evidence and the "
                    f"default provider {default!r} is unavailable"
                )
            return _decide(
                "benchmark_aware", default, registry, context, candidates, exclusions,
                reason=(
                    f"benchmark-aware routing: insufficient evidence "
                    f"(<{self._min_samples} samples) for all candidates; "
                    f"fell back to default {default!r}"
                ),
                metadata={"insufficient_evidence": insufficient, "fallback": True},
            )

        # Highest score wins; ties broken deterministically by name.
        scored.sort(key=lambda t: (-t[1], t[0]))
        best_name, best_score, best_components, best_ev, best_categories, best_category = scored[0]
        scores = [
            CandidateScore(
                provider_name=n,
                model_name=registry.get_config(n).model,
                score=round(s, 4),
                available=True,
                reason=(
                    f"success={ev.success_rate:.2f} invalid={ev.invalid_action_rate:.2f} "
                    f"latency={ev.avg_latency_ms}"
                ),
            )
            for n, s, _c, ev, _cats, _eff in scored
        ]
        # Also show excluded/insufficient candidates for transparency.
        for n in insufficient:
            scores.append(
                CandidateScore(
                    provider_name=n,
                    model_name=registry.get_config(n).model,
                    score=0.0,
                    available=True,
                    excluded_reason=f"insufficient evidence (<{self._min_samples} samples)",
                )
            )
        for n, why in exclusions.items():
            scores.append(
                CandidateScore(
                    provider_name=n,
                    model_name=registry.get_config(n).model,
                    score=0.0,
                    available=False,
                    excluded_reason=why,
                )
            )

        return RoutingDecision(
            provider_name=best_name,
            model_name=registry.get_config(best_name).model,
            policy="benchmark_aware",
            reason=(
                f"benchmark-aware routing selected {best_name!r} with score "
                f"{best_score:.3f} (success_rate={best_ev.success_rate:.2f})"
            ),
            candidate_scores=scores,
            metadata={
                "best_score": round(best_score, 4),
                "score_components": best_components,
                "category": best_category,
                "categories": best_categories,
                "min_samples": self._min_samples,
                "scored": [n for n, _, _, _ in scored],
                "insufficient_evidence": insufficient,
            },
        )
