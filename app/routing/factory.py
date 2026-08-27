"""M8 — builds provider instances from typed configuration.

All provider construction is centralised here; no other module scatters
provider construction (§34).  Secrets come from the environment via
``api_key_env`` and are never stored on the config object.
"""

from __future__ import annotations

import logging
import os

from app.models.base import ModelProvider
from app.models.openai_compatible import OpenAICompatibleProvider
from app.routing.models import ModelProviderConfig

logger = logging.getLogger("huginn.routing")


def build_provider(config: ModelProviderConfig) -> ModelProvider:
    """Construct a live provider from a validated :class:`ModelProviderConfig`."""
    api_key = ""
    if config.api_key_env:
        api_key = os.environ.get(config.api_key_env, "")
        if not api_key:
            logger.warning(
                "Model %r references api_key_env %r which is not set in the environment",
                config.name, config.api_key_env,
            )
    return OpenAICompatibleProvider(
        base_url=config.base_url,
        api_key=api_key,
        model_name=config.model,
    )


def build_default_from_settings(*, base_url: str, api_key: str, model_name: str) -> ModelProviderConfig:
    """Synthesise a single default provider config from legacy ``settings``.

    Used when ``config/models.json`` is absent so M7 behaviour is preserved
    exactly (one provider, selected by the static/default policy).
    """
    return ModelProviderConfig(
        name=model_name or "default",
        provider="openai_compatible",
        base_url=base_url,
        model=model_name,
        api_key_env=None,
        enabled=True,
        is_default=True,
        tags=["default"],
        privacy=(
            Privacy.CLOUD
            if base_url.startswith(("http://", "https://")) and "localhost" not in base_url
            and "127.0.0.1" not in base_url
            else Privacy.LOCAL
        ),
    )


from app.routing.models import Privacy  # noqa: E402
