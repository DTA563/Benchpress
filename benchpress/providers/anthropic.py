"""Async provider for the Anthropic Messages API."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from benchpress.pricing import estimate_cost_usd
from benchpress.providers.base import BaseProvider, ProviderError
from benchpress.schema import ProviderRequest, ProviderResponse, ToolCall

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024


def resolve_anthropic_messages_url(request: ProviderRequest) -> str:
    """Resolve the Anthropic /v1/messages endpoint without duplicating /v1."""
    raw_base = request.base_url or os.getenv("ANTHROPIC_BASE_URL", DEFAULT_ANTHROPIC_BASE_URL)
    base = raw_base.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/messages"
    return f"{base}/v1/messages"


def _build_messages(user_input: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(user_input, str):
        return [{"role": "user", "content": user_input}]
    return [msg for msg in user_input if msg.get("role") != "system"]


def _translate_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    translated: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            func = tool["function"]
            anthropic_tool: dict[str, Any] = {
                "name": func.get("name") or "",
                "input_schema": func.get("parameters") or {"type": "object", "properties": {}},
            }
            if func.get("description") is not None:
                anthropic_tool["description"] = func["description"]
            translated.append(anthropic_tool)
        else:
            translated.append(tool)
    return translated


def _parse_content_blocks(content: list[Any]) -> tuple[str, list[ToolCall]]:
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            block_text = block.get("text")
            if isinstance(block_text, str):
                text_parts.append(block_text)
        elif block_type == "tool_use":
            raw_input = block.get("input")
            arguments = raw_input if isinstance(raw_input, dict) else {}
            tool_calls.append(
                ToolCall(
                    id=block.get("id"),
                    name=block.get("name") or "",
                    arguments=arguments,
                )
            )
    return "".join(text_parts), tool_calls


class AnthropicProvider(BaseProvider):
    """Calls the Anthropic Messages API (/v1/messages)."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client

    def _resolve_api_key(self, request: ProviderRequest) -> str:
        env_var = request.api_key_env or "ANTHROPIC_API_KEY"
        api_key = os.getenv(env_var)
        if not api_key:
            raise ProviderError(
                f"Missing API key environment variable '{env_var}' for provider "
                f"'{request.provider}'.",
                is_config_error=True,
            )
        return api_key

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        api_key = self._resolve_api_key(request)
        url = resolve_anthropic_messages_url(request)

        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
            "temperature": request.temperature,
            "messages": _build_messages(request.user_input),
        }
        if request.system_prompt:
            payload["system"] = request.system_prompt
        if request.tools:
            payload["tools"] = _translate_tools(request.tools)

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

        if not isinstance(data, dict):
            raise ProviderError(
                f"Provider '{request.provider}' response JSON must be an object."
            )

        content = data.get("content")
        if not isinstance(content, list):
            raise ProviderError(
                f"Provider '{request.provider}' response missing 'content' array."
            )

        text, tool_calls = _parse_content_blocks(content)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        total_tokens = prompt_tokens + completion_tokens

        cost = estimate_cost_usd(
            model=request.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider="anthropic",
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
