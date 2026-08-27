"""M8 — routing-specific errors.

These are kept small and explicit.  Routing failures are *controlled* — they
surface before any model reasoning begins (or, for resume, instead of silently
switching the pinned provider).

``PinnedProviderUnavailableError`` is also an :class:`AgentRuntimeError` so the
engine's existing ``run()`` failure path handles it as a normal FAILED Run
instead of crashing the process.
"""

from __future__ import annotations

from app.runtime.errors import AgentRuntimeError


class RoutingError(Exception):
    """Base class for model-routing failures."""


class NoAvailableModelError(RoutingError):
    """No provider satisfied the routing constraints."""


class ModelCapabilityError(RoutingError):
    """A required capability is not supported by any candidate provider."""


class RoutingConfigurationError(RoutingError):
    """The model/router configuration is invalid (e.g. no default provider)."""


class PinnedProviderUnavailableError(AgentRuntimeError, RoutingError):
    """A resumed Run's pinned provider is no longer available.

    Raised explicitly so a resumed Run fails loudly instead of being silently
    rerouted to a different provider (which would change run semantics).
    """

    def __init__(self, provider_name: str, reason: str | None = None) -> None:
        message = f"Pinned model provider {provider_name!r} is unavailable"
        if reason:
            message = f"{message}: {reason}"
        super().__init__(message)
        self.provider_name = provider_name
        self.reason = reason
