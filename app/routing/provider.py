"""M8 — RoutedModelProvider: the provider-like abstraction the engine uses.

It satisfies the :class:`ModelProvider` contract (``generate``), so the engine
never needs to know routing exists.  Selection happens **once per Run** via
:meth:`begin_run` (called by the engine right after the Run is created, and
again on resume).  The chosen provider is pinned to the Run and looked up per
call via a context variable, so concurrent Runs on the same provider object
stay isolated.

Resume semantics: if a Run already has ``selected_provider`` persisted, the
pinned provider is validated for availability and re-used — never rerouted.
If it is unavailable, :class:`PinnedProviderUnavailableError` is raised before
any model call (§13).
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from typing import Any, Optional

from app.models.base import Message, ModelProvider, ToolSchema
from app.routing.errors import (
    NoAvailableModelError,
    PinnedProviderUnavailableError,
    RoutingConfigurationError,
)
from app.routing.models import (
    ModelProviderConfig,
    RoutingContext,
    RoutingDecision,
)
from app.routing.registry import ModelProviderRegistry
from app.telemetry.models import TelemetryEvent, TelemetryEventType

logger = logging.getLogger("huginn.routing")

_run_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "routed_run_id", default=None
)


class RoutedModelProvider:
    """Selects and pins a concrete provider per Run; delegates generate()."""

    def __init__(
        self,
        registry: ModelProviderRegistry,
        router: Any,  # ModelRouter protocol — avoids import cycle
        telemetry_service=None,
        *,
        policy_name: str = "static",
    ) -> None:
        self._registry = registry
        self._router = router
        self._telemetry = telemetry_service
        self._policy_name = policy_name
        self._pins: dict[str, Any] = {}  # run_id -> ModelProvider instance

    # --------------------------------------------------------- context build

    def build_context(
        self,
        run,
        *,
        task=None,
        goal: str = "",
        **hints: Any,
    ) -> RoutingContext:
        """Build a RoutingContext from Run/Task state plus engine-supplied hints."""
        return RoutingContext(
            goal=goal,
            task_tags=list(hints.get("task_tags") or []),
            run_id=run.id,
            step_number=hints.get("step_number"),
            requires_tools=bool(hints.get("requires_tools", True)),
            requires_mcp=bool(hints.get("requires_mcp", False)),
            memory_enabled=bool(hints.get("memory_enabled", False)),
            approval_sensitive=bool(hints.get("approval_sensitive", False)),
            estimated_complexity=hints.get("estimated_complexity", "medium"),
            privacy_requirement=hints.get("privacy_requirement", "any"),
            preferred_low_latency=bool(hints.get("preferred_low_latency", False)),
            task_category=hints.get("task_category"),
        )

    # -------------------------------------------------------------- begin run

    async def begin_run(
        self,
        run,
        *,
        task=None,
        goal: str = "",
        routing_context: Optional[RoutingContext] = None,
        **hints: Any,
    ) -> RoutingDecision:
        """Route once for this Run (or re-validate its pinned provider).

        Returns the :class:`RoutingDecision`; the engine is responsible for
        persisting the decision fields onto the Run row.
        """
        task_id = task.id if task is not None else (getattr(run, "task_id", None))
        _run_id_var.set(run.id)

        # ---- Resume: honour the already-pinned provider (no reroute) ----
        if getattr(run, "selected_provider", None):
            return self._resume_pinned(run, task_id)

        context = routing_context or self.build_context(
            run, task=task, goal=goal, **hints
        )
        started = time.monotonic()
        self._emit(
            TelemetryEventType.MODEL_ROUTING_STARTED,
            task_id=task_id, run_id=run.id,
            payload={"policy": self._policy_name, "goal": (goal or "")[:200]},
        )
        try:
            decision = await self._router.select(context, self._registry)
        except (NoAvailableModelError, RoutingConfigurationError) as exc:
            self._emit(
                TelemetryEventType.MODEL_ROUTING_FAILED,
                task_id=task_id, run_id=run.id,
                success=False, error_code=type(exc).__name__,
                duration_ms=(time.monotonic() - started) * 1000.0,
                payload={"policy": self._policy_name, "error_message": str(exc)[:500]},
            )
            raise

        try:
            provider = self._registry.get(decision.provider_name)
        except RoutingConfigurationError as exc:
            self._emit(
                TelemetryEventType.MODEL_ROUTING_FAILED,
                task_id=task_id, run_id=run.id,
                success=False, error_code="PROVIDER_LOOKUP_FAILED",
                duration_ms=(time.monotonic() - started) * 1000.0,
                payload={"policy": self._policy_name, "error_message": str(exc)[:500]},
            )
            raise NoAvailableModelError(str(exc)) from exc

        self._pins[run.id] = provider
        self._emit(
            TelemetryEventType.MODEL_ROUTING_COMPLETED,
            task_id=task_id, run_id=run.id,
            success=True,
            duration_ms=(time.monotonic() - started) * 1000.0,
            payload={
                "policy": decision.policy,
                "selected_provider": decision.provider_name,
                "selected_model": decision.model_name,
                "reason": decision.reason[:500],
                "candidate_count": len(decision.candidate_scores),
                "scores": [
                    {"provider": c.provider_name, "score": c.score}
                    for c in decision.candidate_scores
                ],
            },
        )
        return decision

    def _resume_pinned(self, run, task_id) -> RoutingDecision:
        """Re-validate and re-pin a resumed Run's persisted provider."""
        provider_name = run.selected_provider
        _run_id_var.set(run.id)
        if not self._registry.is_available(provider_name):
            self._emit(
                TelemetryEventType.MODEL_ROUTING_FAILED,
                task_id=task_id, run_id=run.id,
                success=False, error_code="PINNED_PROVIDER_UNAVAILABLE",
                payload={"selected_provider": provider_name},
            )
            raise PinnedProviderUnavailableError(provider_name)
        try:
            provider = self._registry.get(provider_name)
        except RoutingConfigurationError as exc:
            raise PinnedProviderUnavailableError(provider_name, str(exc)) from exc
        self._pins[run.id] = provider
        return RoutingDecision(
            provider_name=provider_name,
            model_name=getattr(run, "selected_model", "") or self._registry.get_config(provider_name).model,
            policy=getattr(run, "routing_policy", "resumed") or "resumed",
            reason="resumed Run reuses its originally pinned provider (no reroute)",
            metadata={"resumed": True},
        )

    # --------------------------------------------------------------- generate

    async def generate(
        self, messages: list[Message], tools: list[ToolSchema]
    ) -> Any:
        run_id = _run_id_var.get()
        if run_id is None or run_id not in self._pins:
            raise RoutingConfigurationError(
                "RoutedModelProvider.generate() called before begin_run() for this Run"
            )
        provider = self._pins[run_id]
        return await provider.generate(messages, tools)

    # ----------------------------------------------------- route preview (§40)

    async def preview(self, context: RoutingContext) -> RoutingDecision:
        """Evaluate routing without creating a Run or calling the model.

        Useful for debugging routing before a real run starts.
        """
        started = time.monotonic()
        try:
            decision = await self._router.select(context, self._registry)
        except Exception as exc:  # noqa: BLE001
            self._emit(
                TelemetryEventType.MODEL_ROUTING_FAILED,
                task_id=context.run_id or "preview", run_id=context.run_id or "preview",
                success=False, error_code=type(exc).__name__,
                duration_ms=(time.monotonic() - started) * 1000.0,
                payload={"policy": self._policy_name, "error_message": str(exc)[:500]},
            )
            raise
        self._emit(
            TelemetryEventType.MODEL_ROUTING_COMPLETED,
            task_id=context.run_id or "preview", run_id=context.run_id or "preview",
            success=True,
            duration_ms=(time.monotonic() - started) * 1000.0,
            payload={
                "policy": decision.policy,
                "selected_provider": decision.provider_name,
                "selected_model": decision.model_name,
                "reason": decision.reason[:500],
                "preview": True,
            },
        )
        return decision

    # ------------------------------------------------------------------ helper

    def _emit(self, event_type, *, task_id, run_id, **kwargs) -> None:
        if self._telemetry is None:
            return
        event = TelemetryEvent(
            task_id=task_id or "unknown",
            run_id=run_id or "unknown",
            step_number=kwargs.get("step_number"),
            event_type=event_type,
            duration_ms=kwargs.get("duration_ms"),
            success=kwargs.get("success"),
            error_code=kwargs.get("error_code"),
            payload=kwargs.get("payload") or {},
        )
        try:
            self._telemetry.record(event)
        except Exception:  # noqa: BLE001 — telemetry must never break routing
            logger.debug("routing telemetry emit failed", exc_info=True)


_ = (ModelProviderConfig, asyncio)
