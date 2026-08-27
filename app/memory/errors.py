"""M3 memory errors.

Adapter failures are normalised into typed *results* (success=False) rather
than exceptions, so the engine degrades gracefully.  ``MemoryProviderError``
is reserved for hard programming/configuration errors that should not be
silently retried (e.g. a malformed provider response).
"""

from __future__ import annotations


class MemoryError(Exception):
    """Base for memory-provider errors."""


class MemoryProviderError(MemoryError):
    """A provider returned an unusable response (caller may retry)."""


class MemoryRetrievalError(MemoryError):
    """Raised only for provider-level retrieval failures that are not
    transient/network errors (those are returned as success=False results)."""


class MemoryWriteError(MemoryError):
    """Raised only for provider-level write failures that are not
    transient/network errors."""
