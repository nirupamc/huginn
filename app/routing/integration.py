"""M8 — integration helpers that compose the routing subsystem (DI).

These are the single place that knows how to turn :class:`app.config.Settings`
into a registry + router + routed provider.  AppContext calls
:func:`build_routing_subsystem`; the CLI/API and evaluation reuse the same
builders so behaviour is identical everywhere (§35).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from app.config import Settings, settings as _default_settings
from app.routing.errors import RoutingConfigurationError
from app.routing.factory import build_default_from_settings, build_provider
from app.routing.models import ModelProviderConfig, RoutingPolicyName
from app.routing.registry import ModelProviderRegistry
from app.routing.policies import (
    BenchmarkAwareRouter,
    StaticRouter,
    TagBasedRouter,
)
from app.routing.provider import RoutedModelProvider

logger = logging.getLogger("huginn.routing")


def build_registry(
    settings: Settings | None = None, telemetry_service=None
) -> ModelProviderRegistry:
    """Build a provider registry from ``config/models.json`` or settings."""
    settings = settings or _default_settings
    registry = ModelProviderRegistry()

    configs = _load_configs(settings)
    if not configs:
        # No models.json → one provider derived from legacy settings (M7 parity).
        cfg = build_default_from_settings(
            base_url=settings.model_base_url,
            api_key=settings.model_api_key,
            model_name=settings.model_name,
        )
        configs = [cfg]

    for cfg in configs:
        if not cfg.enabled:
            registry._configs[cfg.name] = cfg  # type: ignore[attr-defined]
            continue
        try:
            provider = build_provider(cfg)
        except Exception as exc:  # noqa: BLE001 — surface clearly, continue
            logger.warning("Skipping provider %r (build failed): %r", cfg.name, exc)
            continue
        registry.register(cfg, provider)

    if not registry.list_enabled():
        raise RoutingConfigurationError("no enabled model providers could be built")
    return registry


def _load_configs(settings: Settings) -> list[ModelProviderConfig]:
    from app.routing.config import load_model_config

    path = getattr(settings, "models_config_path", None)
    if not path:
        return []
    try:
        return load_model_config(path)
    except RoutingConfigurationError:
        raise
    except Exception as exc:  # noqa: BLE001 — don't crash the whole context
        logger.warning("Model config failed to load: %r", exc)
        return []


def build_router(
    settings: Settings | None,
    registry: ModelProviderRegistry,
    database: Any = None,
    telemetry_service=None,
) -> Any:
    """Build the configured routing policy."""
    settings = settings or _default_settings
    policy = getattr(settings, "routing_policy", "static") or "static"
    try:
        policy_name = RoutingPolicyName(policy)
    except ValueError:
        logger.warning("Unknown routing_policy %r; using static", policy)
        policy_name = RoutingPolicyName.STATIC

    if policy_name is RoutingPolicyName.BENCHMARK_AWARE:
        evidence = _evidence_source(database)
        if evidence is None:
            logger.warning("Benchmark-aware router requested but no evidence source; using static")
            return StaticRouter()
        return BenchmarkAwareRouter(evidence)

    if policy_name is RoutingPolicyName.TAG_BASED:
        return TagBasedRouter()

    return StaticRouter()


def _evidence_source(database: Any):
    """Return an evidence source backed by the evaluation repository, if possible."""
    if database is None:
        return None
    try:
        from app.persistence.repositories.sqlite_evaluation import (
            SqliteEvaluationRepository,
        )

        return SqliteEvaluationRepository(database)
    except Exception:  # noqa: BLE001
        return None


def build_routed_provider(
    settings: Settings | None,
    registry: ModelProviderRegistry,
    router: Any,
    telemetry_service=None,
) -> RoutedModelProvider:
    """Compose the routed provider used by the engine."""
    settings = settings or _default_settings
    policy = getattr(settings, "routing_policy", "static") or "static"
    return RoutedModelProvider(
        registry, router, telemetry_service=telemetry_service, policy_name=policy
    )


def build_routing_subsystem(settings: Settings | None, database: Any, telemetry_service=None):
    """One-shot builder returning (registry, router, routed_provider)."""
    registry = build_registry(settings, telemetry_service)
    router = build_router(settings, registry, database, telemetry_service)
    provider = build_routed_provider(settings, registry, router, telemetry_service)
    return registry, router, provider


_ = Optional
