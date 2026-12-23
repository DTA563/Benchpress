"""Abstract provider interface and normalized error type."""

from __future__ import annotations

from abc import ABC, abstractmethod

from benchpress.schema import ProviderRequest, ProviderResponse


class ProviderError(Exception):
    """Raised when a provider configuration or runtime request fails."""

    def __init__(self, message: str, *, is_config_error: bool = False) -> None:
        super().__init__(message)
        self.is_config_error = is_config_error


class BaseProvider(ABC):
    """Unified async interface implemented by every Benchpress LLM provider."""

    @abstractmethod
    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        """Execute a single completion request and return a normalized ProviderResponse."""
