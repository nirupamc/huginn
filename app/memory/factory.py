"""Factory for selecting the memory provider from configuration (M3)."""

from __future__ import annotations

from app.memory.base import MemoryProvider
from app.memory.null import NullMemoryProvider


def build_memory_provider(settings) -> MemoryProvider:
    """Build the configured :class:`MemoryProvider` (default: disabled)."""
    name = (settings.memory_provider or "none").strip().lower()
    if name in ("none", "", "null", "disabled"):
        return NullMemoryProvider()
    if name == "munin":
        from app.memory.munin import MuninMemoryProvider

        return MuninMemoryProvider(
            base_url=settings.munin_base_url,
            namespace=settings.munin_namespace,
            api_key=getattr(settings, "munin_api_key", "") or "",
            timeout_seconds=settings.munin_timeout_seconds,
            default_limit=settings.memory_retrieval_limit,
        )
    raise ValueError(f"Unknown memory provider: {name!r}")
