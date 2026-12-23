"""Async provider for OpenAI-compatible Chat Completions APIs and local Ollama."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from benchpress.pricing import estimate_cost_usd
from benchpress.providers.base import BaseProvider, ProviderError
from benchpress.schema import ProviderRequest, ProviderResponse, ToolCall

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"


def resolve_openai_compat_base_url(request: ProviderRequest) -> str:
    """Resolve the effective base URL for openai, ollama, or custom OpenAI-compatible APIs."""
    if request.base_url:
        return request.base_url.rstrip("/")

    if request.provider.lower() == "ollama":
        host = os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).rstrip("/")
        if host.endswith("/v1"):
            return host
        return f"{host}/v1"

    return os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).rstrip("/")


def _build_messages(request: ProviderRequest) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if request.system_prompt:
        messages.append({"role": "system", "content": request.system_prompt})

    if isinstance(request.user_input, str):
        messages.append({"role": "user", "content": request.user_input})
    else:
        messages.extend(request.user_input)
    return messages


def _parse_tool_calls(raw_tool_calls: Any) -> list[ToolCall]:
    if not isinstance(raw_tool_calls, list):
        return []
    parsed: list[ToolCall] = []
    for item in raw_tool_calls:
        if not isinstance(item, dict):
            continue
        func = item.get("function") or {}
        name = func.get("name") or item.get("name") or ""
        raw_args = func.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                arguments = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                arguments = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            arguments = raw_args
        else:
            arguments = {}
        parsed.append(ToolCall(id=item.get("id"), name=name, arguments=arguments))
    return parsed


class OpenAICompatProvider(BaseProvider):
    """Calls any OpenAI-compatible /chat/completions endpoint, including Ollama."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client

    def _resolve_api_key(self, request: ProviderRequest) -> str | None:
        provider_name = request.provider.lower()
        if provider_name == "ollama" and not request.api_key_env:
            return None

        env_var = request.api_key_env or "OPENAI_API_KEY"
        api_key = os.getenv(env_var)
        if not api_key:
            raise ProviderError(
                f"Missing API key environment variable '{env_var}' for provider "
                f"'{request.provider}'.",
                is_config_error=True,
            )
        return api_key

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        base_url = resolve_openai_compat_base_url(request)
        api_key = self._resolve_api_key(request)
        url = f"{base_url}/chat/completions"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": _build_messages(request),
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools

        start = time.perf_counter()
        try:
            if self._client is not None:
                resp = await self._client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=request.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                    resp = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Request to {url} timed out after {request.timeout_seconds}s: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"HTTP error calling {url}: {exc}") from exc
        latency_ms = (time.perf_counter() - start) * 1000.0

        if resp.status_code >= 400:
            body_preview = resp.text.strip()[:300]
            raise ProviderError(
                f"Provider '{request.provider}' returned HTTP {resp.status_code}: {body_preview}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"Provider '{request.provider}' returned invalid JSON from {url}: {exc}"
            ) from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                f"Provider '{request.provider}' response missing non-empty 'choices' array."
            )

        message = choices[0].get("message") or {}
        content = message.get("content")
        text = content if isinstance(content, str) else ""
        tool_calls = _parse_tool_calls(message.get("tool_calls"))

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        cost = estimate_cost_usd(
            model=request.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider=request.provider,
        )

        return ProviderResponse(
            text=text,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
            cached=False,
            raw=data,
        )
