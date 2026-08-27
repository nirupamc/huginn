"""M8 — model configuration loading & validation.

Configuration lives in a version-controlled JSON file (``config/models.json``
by default; override via ``HUGINN_MODELS_CONFIG``).  Secrets are referenced by
``api_key_env`` (an environment-variable *name*), substituted from the process
environment only at provider-build time — they are never logged or persisted.

Validation fails clearly *before* any provider is built (§41): duplicate names,
no default provider, malformed URLs, unsupported provider types.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from app.routing.errors import RoutingConfigurationError
from app.routing.models import ModelProviderConfig, Privacy

logger = logging.getLogger("huginn.routing")

DEFAULT_CONFIG_PATH = Path("config/models.json")

_ENV_REF_ANYWHERE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _substitute_str(value: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        return os.environ.get(match.group(1), "")

    return _ENV_REF_ANYWHERE.sub(_replace, value)


def _substitute_deep(value: Any) -> Any:
    if isinstance(value, str):
        return _substitute_str(value)
    if isinstance(value, dict):
        return {k: _substitute_deep(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_deep(v) for v in value]
    return value


def validate_config_data(data: Any) -> list[ModelProviderConfig]:
    """Validate raw parsed config into typed provider configs.

    Raises :class:`RoutingConfigurationError` with an aggregated message.
    """
    if not isinstance(data, dict):
        raise RoutingConfigurationError("Model config root must be a JSON object")

    unknown_top = set(data.keys()) - {"version", "models"}
    if unknown_top:
        raise RoutingConfigurationError(f"unknown top-level keys: {sorted(unknown_top)}")

    raw_models = data.get("models", [])
    if not isinstance(raw_models, list):
        raise RoutingConfigurationError("'models' must be a list")

    configs: list[ModelProviderConfig] = []
    problems: list[str] = []
    seen_names: set[str] = set()
    default_count = 0

    for i, raw in enumerate(raw_models):
        if not isinstance(raw, dict):
            problems.append(f"models[{i}] must be an object")
            continue

        name = raw.get("name")
        if not name or not str(name).strip():
            problems.append(f"models[{i}]: 'name' is required")
            continue
        name = str(name).strip()
        if name in seen_names:
            problems.append(f"models[{i}]: duplicate provider name {name!r}")
            continue
        seen_names.add(name)

        provider = raw.get("provider", "openai_compatible")
        if provider != "openai_compatible":
            problems.append(
                f"models[{i}] ({name!r}): unsupported provider {provider!r} "
                f"(only 'openai_compatible' is supported in M8)"
            )
            continue

        try:
            cfg = ModelProviderConfig.model_validate(_substitute_deep(raw))
        except Exception as exc:  # pydantic + semantic errors → clear message
            problems.append(f"models[{i}] ({name!r}): {exc}")
            continue

        if cfg.enabled and not cfg.base_url:
            problems.append(f"models[{i}] ({name!r}): enabled provider requires 'base_url'")
            continue
        if cfg.enabled and not cfg.model:
            problems.append(f"models[{i}] ({name!r}): enabled provider requires 'model'")
            continue

        if cfg.is_default:
            default_count += 1

        configs.append(cfg)

    if problems:
        raise RoutingConfigurationError("; ".join(problems))

    enabled = [c for c in configs if c.enabled]
    if not enabled:
        raise RoutingConfigurationError("no enabled model providers configured")
    if default_count == 0 and len(enabled) > 1:
        raise RoutingConfigurationError(
            "multiple enabled providers but none marked 'is_default': true"
        )
    if default_count > 1:
        raise RoutingConfigurationError("more than one provider marked 'is_default': true")

    return configs


def load_model_config(path: str | Path | None = None) -> list[ModelProviderConfig]:
    """Load + validate the model configuration file.

    Returns an empty list when no config file exists (M8 simply inactive —
    callers fall back to a single settings-derived provider).
    """
    resolved = Path(path or os.environ.get("HUGINN_MODELS_CONFIG", DEFAULT_CONFIG_PATH))
    if not resolved.exists():
        return []
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RoutingConfigurationError(f"invalid JSON in {resolved}: {exc}") from exc
    configs = validate_config_data(data)
    logger.info(
        "Loaded model config from %s (%d provider(s), %d enabled)",
        resolved, len(configs), sum(1 for c in configs if c.enabled),
    )
    return configs


_ = Privacy  # re-exported for convenience
