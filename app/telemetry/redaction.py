"""Secret redaction for telemetry payloads (M5).

Telemetry must never persist credentials.  ``redact`` walks any JSON-safe
structure and replaces values whose *keys* look secret-bearing with
``"[REDACTED]"`` — case-insensitively, recursively, without mutating the
input object.

Matched key concepts (substring match after normalising ``-`` to ``_``):

    authorization, api_key, apikey, token, password, secret, cookie

LLM token-accounting fields are explicit safe-list exceptions — they contain
the word "token" but are usage counters, never credentials:

    prompt_tokens, completion_tokens, total_tokens

This is deliberately small: a targeted guard against common credential field
names, not a general DLP system.
"""

from __future__ import annotations

import re
from typing import Any

REDACTED = "[REDACTED]"

_SECRET_KEY_MARKERS: tuple[str, ...] = (
    "authorization",
    "api_key",
    "apikey",
    "token",
    "password",
    "secret",
    "cookie",
)

# Telemetry vocabulary that legitimately contains a marker substring.
_SAFE_KEY_PATTERN = re.compile(
    r"^(?:prompt|completion|total|input|output)_?tokens$"
)


def _is_secret_key(key: str) -> bool:
    lowered = key.lower().replace("-", "_")
    if _SAFE_KEY_PATTERN.match(lowered):
        return False
    return any(marker in lowered for marker in _SECRET_KEY_MARKERS)


def redact(value: Any) -> Any:
    """Return a redacted deep copy of *value*.

    Dict values under secret-looking keys become ``"[REDACTED]"``; every other
    structure is copied recursively.  Non-dict keys (e.g. list items) are
    walked structurally — only mapping keys trigger redaction.
    """
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and _is_secret_key(key):
                out[key] = REDACTED
            else:
                out[key] = redact(item)
        return out
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    # Scalars (str/int/float/bool/None) pass through unchanged.
    return value
