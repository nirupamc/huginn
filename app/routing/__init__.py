"""M8 — Multi-Model Routing.

Routing sits between the AgentEngine and concrete model providers.  The engine
depends only on a provider-like abstraction (:class:`RoutedModelProvider`),
which selects and pins one provider per Run via a pluggable
:class:`ModelRouter` policy.  All selection is deterministic and explainable.
"""

from app.routing.errors import (
    ModelCapabilityError,
    NoAvailableModelError,
    PinnedProviderUnavailableError,
    RoutingConfigurationError,
)
from app.routing.models import (
    BenchmarkSummary,
    CandidateScore,
    ModelCapability,
    ModelProviderConfig,
    Privacy,
    ProviderHealth,
    RoutingContext,
    RoutingDecision,
    RoutingPolicyName,
)
from app.routing.policies import (
    BenchmarkAwareRouter,
    ModelRouter,
    StaticRouter,
    TagBasedRouter,
)
from app.routing.provider import RoutedModelProvider
from app.routing.registry import ModelProviderRegistry

__all__ = [
    "RoutedModelProvider",
    "StaticRouter",
    "TagBasedRouter",
    "BenchmarkAwareRouter",
    "ModelProviderRegistry",
    "ModelProviderConfig",
    "ModelCapability",
    "RoutingContext",
    "RoutingDecision",
    "CandidateScore",
    "RoutingPolicyName",
    "Privacy",
    "ProviderHealth",
    "BenchmarkSummary",
    "ModelRouter",
    "NoAvailableModelError",
    "ModelCapabilityError",
    "PinnedProviderUnavailableError",
    "RoutingConfigurationError",
]
