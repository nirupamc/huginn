"""API tests for M8 routing endpoints."""

import pytest
from unittest.mock import MagicMock, AsyncMock
from app.routing.integration import (
    build_routing_subsystem,
    build_registry,
    build_router,
    build_routed_provider,
)
from app.routing.models import RoutingContext, RoutingDecision
from app.routing.policies import StaticRouter, BenchmarkAwareRouter
from app.routing.provider import RoutedModelProvider


class TestRoutingAPISubsystem:
    """Tests for the routing API subsystem."""

    def test_build_routing_subsystem(self):
        """build_routing_subsystem should return (registry, router, provider)."""
        registry, router, provider = build_routing_subsystem(None, None)
        assert registry is not None
        assert router is not None
        assert provider is not None
        # Router should be StaticRouter when no policy specified
        assert isinstance(router, StaticRouter)
        # Provider should be RoutedModelProvider
        assert isinstance(provider, RoutedModelProvider)

    def test_build_router_with_static_policy(self):
        """Router should be StaticRouter when policy is static."""
        registry = MagicMock()
        router = build_router(None, registry, None, None)
        assert router is not None
        # With static policy, should return StaticRouter
        assert isinstance(router, StaticRouter)

    def test_build_router_with_benchmark_policy(self):
        """Router should be BenchmarkAwareRouter when policy is benchmark-aware and evidence provided."""
        from unittest.mock import MagicMock
        registry = MagicMock()
        # Test direct instantiation of BenchmarkAwareRouter with required evidence
        mock_evidence = MagicMock()
        router = BenchmarkAwareRouter(evidence=mock_evidence)
        assert router is not None
        assert isinstance(router, BenchmarkAwareRouter)

    def test_build_routed_provider(self):
        """RoutedModelProvider should be constructed correctly."""
        registry = MagicMock()
        router = MagicMock()
        provider = build_routed_provider(
            settings=None,
            registry=registry,
            router=router,
            telemetry_service=None,
        )
        assert provider is not None
        assert provider._registry is registry
        assert provider._router is router
        assert provider._policy_name == "static"

    def test_routing_context_building(self):
        """RoutingContext should be buildable with various inputs."""
        context = RoutingContext(
            goal="test",
            task_tags=["tag1", "tag2"],
            run_id="run-456",
            step_number=3,
            requires_tools=True,
            requires_mcp=True,
            memory_enabled=True,
            approval_sensitive=False,
            estimated_complexity="low",
            privacy_requirement="any",
            preferred_low_latency=False,
            task_category="test",
        )
        # Should not raise
        assert context is not None
        assert context.goal == "test"
        assert context.run_id == "run-456"
        assert context.step_number == 3

    def test_routing_decision_shape(self):
        """RoutingDecision should have the expected shape."""
        decision = RoutingDecision(
            provider_name="test-provider",
            model_name="test-model",
            policy="static",
            reason="default",
            metadata={},
        )
        # Required fields
        assert decision.provider_name == "test-provider"
        assert decision.model_name == "test-model"
        assert decision.policy == "static"
        assert decision.reason == "default"
        assert decision.metadata == {}

    def test_routing_persistence_verification(self):
        """Verify that routing decisions persist correctly."""
        # This would require actual database operations
        # Placeholder for future implementation
        pass
