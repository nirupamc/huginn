"""M8 — provider registry.

Holds every configured provider instance alongside its typed config.  Routing
policies consult the registry for candidates; it does NOT contain routing
policy (kept separate per §4).  Health is tracked but never consulted
automatically during routing unless explicitly refreshed — providers default
to available so routing works without live servers.
"""

from __future__ import annotations

import logging
from typing import Optional

import httpx

from app.models.base import ModelProvider
from app.routing.errors import RoutingConfigurationError
from app.routing.models import ModelProviderConfig, ProviderHealth

logger = logging.getLogger("huginn.routing")


class ModelProviderRegistry:
    """Registry of configured model providers keyed by name."""

    def __init__(self) -> None:
        self._providers: dict[str, ModelProvider] = {}
        self._configs: dict[str, ModelProviderConfig] = {}
        self._health: dict[str, ProviderHealth] = {}

    # --------------------------------------------------------------- register

    def register(
        self,
        config: ModelProviderConfig,
        provider: ModelProvider,
    ) -> None:
        if config.name in self._configs:
            raise RoutingConfigurationError(f"duplicate provider name {config.name!r}")
        if config.is_default and self.get_default() is not None:
            raise RoutingConfigurationError(
                f"default provider already registered ({self.get_default()})"
            )
        self._configs[config.name] = config
        self._providers[config.name] = provider
        self._health[config.name] = ProviderHealth(name=config.name, available=True)

    # ------------------------------------------------------------------ lookup

    def get(self, name: str) -> ModelProvider:
        if name not in self._providers:
            raise RoutingConfigurationError(f"unknown provider {name!r}")
        return self._providers[name]

    def get_config(self, name: str) -> ModelProviderConfig:
        if name not in self._configs:
            raise RoutingConfigurationError(f"unknown provider {name!r}")
        return self._configs[name]

    def names(self) -> list[str]:
        return list(self._configs.keys())

    def get_default(self) -> Optional[str]:
        for name, cfg in self._configs.items():
            if cfg.is_default:
                return name
        # Fall back to the only enabled provider if unambiguous.
        enabled = [n for n, c in self._configs.items() if c.enabled]
        if len(enabled) == 1:
            return enabled[0]
        return None

    def list_enabled(self) -> list[str]:
        return [n for n, c in self._configs.items() if c.enabled]

    def list_available(self) -> list[str]:
        """Enabled providers not currently marked unavailable."""
        return [n for n in self.list_enabled() if self.is_available(n)]

    # ------------------------------------------------------------------ health

    def is_available(self, name: str) -> bool:
        health = self._health.get(name)
        if health is None:
            return self._configs.get(name, None) is not None and self._configs[name].enabled
        return health.available

    def mark_unavailable(self, name: str, error: Optional[str] = None) -> None:
        self._health[name] = ProviderHealth(name=name, available=False, error=error)

    def mark_available(self, name: str) -> None:
        self._health[name] = ProviderHealth(name=name, available=True)

    def health(self, name: str) -> ProviderHealth:
        return self._health.get(
            name, ProviderHealth(name=name, available=self.is_available(name))
        )

    def refresh_health(self, timeout_seconds: float = 2.0) -> dict[str, ProviderHealth]:
        """Ping ``/models`` for each enabled provider; cache availability.

        Failures mark the provider unavailable but do NOT permanently disable
        it (one transient failure is not fatal, §30).
        """
        for name in self.list_enabled():
            cfg = self._configs[name]
            try:
                with httpx.Client(timeout=timeout_seconds) as client:
                    resp = client.get(f"{cfg.base_url.rstrip('/')}/models")
                available = resp.status_code < 500
                if available:
                    self.mark_available(name)
                else:
                    self.mark_unavailable(name, f"HTTP {resp.status_code}")
            except Exception as exc:  # noqa: BLE001 — health is best-effort
                self.mark_unavailable(name, f"{type(exc).__name__}: {exc}")
        return dict(self._health)
