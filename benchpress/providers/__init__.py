"""Provider registry and factory."""

from __future__ import annotations

import httpx

from benchpress.providers.base import BaseProvider, ProviderError
from benchpress.providers.openai_compat import OpenAICompatProvider

_OPENAI_COMPAT_PROVIDERS = {"openai", "ollama", "openai_compatible"}


def get_provider(provider_name: str, client: httpx.AsyncClient | None = None) -> BaseProvider:
    """Instantiate a provider implementation for the configured provider name."""
    normalized = provider_name.lower().strip()
    if normalized in _OPENAI_COMPAT_PROVIDERS:
        return OpenAICompatProvider(client=client)

    raise ProviderError(
        f"Unsupported provider '{provider_name}'. "
        "Supported in v0.1: openai, ollama, openai_compatible.",
        is_config_error=True,
    )
