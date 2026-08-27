"""M8 — typed models for model routing.

Kept deliberately small and provider-neutral.  All secrets stay OUT of these
models: API keys are referenced by *environment variable name* (``api_key_env``),
never stored inline.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


class RoutingPolicyName(str, Enum):
    """Built-in routing policies (selectable by config)."""

    STATIC = "static"
    TAG_BASED = "tag_based"
    BENCHMARK_AWARE = "benchmark_aware"


class Privacy(str, Enum):
    """Where a provider's data physically resides."""

    LOCAL = "local"
    CLOUD = "cloud"


# ---------------------------------------------------------------------------
# Provider configuration (from config/models.json)
# ---------------------------------------------------------------------------


class ModelCapability(BaseModel):
    """Declared capabilities for one provider/model entry."""

    supports_structured_actions: bool = True
    supports_tools: bool = True
    supports_long_context: bool = False


class ModelProviderConfig(BaseModel):
    """One entry in ``config/models.json``.

    Secrets are referenced by environment-variable *name* (``api_key_env``).
    The actual secret value is resolved at provider-build time from the
    process environment and never persisted.
    """

    name: str = Field(min_length=1)
    provider: str = Field(default="openai_compatible", pattern="^(openai_compatible)$")
    base_url: str = Field(default="")
    model: str = Field(default="")
    api_key_env: Optional[str] = None
    enabled: bool = True
    is_default: bool = False
    tags: list[str] = Field(default_factory=list)
    capabilities: ModelCapability = Field(default_factory=ModelCapability)
    privacy: Privacy = Privacy.CLOUD
    # Optional, configured-only metadata (never required for routing).
    input_cost_per_million: Optional[float] = None
    output_cost_per_million: Optional[float] = None
    expected_latency_ms: Optional[float] = None

    @property
    def privacy_requirement(self) -> Literal["local_only", "any"]:
        return "local_only" if self.privacy is Privacy.LOCAL else "any"


# ---------------------------------------------------------------------------
# Routing context & decision
# ---------------------------------------------------------------------------


class RoutingContext(BaseModel):
    """Inputs to a routing decision.  Kept lean — no internal engine objects."""

    goal: str = ""
    task_tags: list[str] = Field(default_factory=list)
    run_id: Optional[str] = None
    step_number: Optional[int] = None
    requires_tools: bool = True
    requires_mcp: bool = False
    memory_enabled: bool = False
    approval_sensitive: bool = False
    estimated_complexity: Literal["low", "medium", "high"] = "medium"
    privacy_requirement: Literal["local_only", "any"] = "any"
    preferred_low_latency: bool = False
    task_category: Optional[str] = None
    # Names of providers known to be available; the router does not need the
    # full registry, but it helps when a context is built outside AppContext.
    available_providers: list[str] = Field(default_factory=list)


class CandidateScore(BaseModel):
    """Per-candidate scoring detail for transparent routing."""

    provider_name: str
    model_name: str
    score: float
    reason: str = ""
    available: bool = True
    excluded_reason: Optional[str] = None


class RoutingDecision(BaseModel):
    """The outcome of a routing decision, persisted on the Run."""

    provider_name: str
    model_name: str
    policy: str
    reason: str
    candidate_scores: list[CandidateScore] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Benchmark evidence (consumed by BenchmarkAwareRouter)
# ---------------------------------------------------------------------------


class BenchmarkSummary(BaseModel):
    """Aggregated M6-style evidence for one provider/model/category."""

    provider_name: str
    model_name: str
    sample_count: int = 0
    success_rate: float = 0.0
    invalid_action_rate: float = 0.0
    avg_latency_ms: Optional[float] = None
    tool_reliability: Optional[float] = None
    category: Optional[str] = None


class ProviderHealth(BaseModel):
    """Lightweight availability snapshot for one provider."""

    name: str
    available: bool = True
    checked_at: datetime = Field(default_factory=_now)
    error: Optional[str] = None
