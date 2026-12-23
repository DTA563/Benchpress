"""Async provider for Google Gemini generateContent API."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from benchpress.pricing import estimate_cost_usd
from benchpress.providers.base import BaseProvider, ProviderError
from benchpress.schema import ProviderRequest, ProviderResponse, ToolCall

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def _resolve_api_key(request: ProviderRequest) -> str:
    if request.api_key_env:
        api_key = os.getenv(request.api_key_env)
        if not api_key:
            raise ProviderError(
                f"Missing API key environment variable '{request.api_key_env}' for provider "
                f"'{request.provider}'.",
                is_config_error=True,
            )
        return api_key

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ProviderError(
            "Missing API key: set 'GEMINI_API_KEY' or 'GOOGLE_API_KEY' for provider "
            f"'{request.provider}'.",
            is_config_error=True,
        )
    return api_key


def _resolve_base_url(request: ProviderRequest) -> str:
    if request.base_url:
        return request.base_url.rstrip("/")
    return os.getenv("GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL).rstrip("/")


def _to_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                parts.append({"text": item})
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append({"text": item["text"]})
            elif isinstance(item, dict):
                parts.append(item)
        return parts
    return [{"text": str(content)}]


def _build_contents_and_system(
    request: ProviderRequest,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    system_parts: list[dict[str, Any]] = []
    if request.system_prompt:
        system_parts.append({"text": request.system_prompt})

    contents: list[dict[str, Any]] = []
    if isinstance(request.user_input, str):
        contents.append({"role": "user", "parts": [{"text": request.user_input}]})
    else:
        for message in request.user_input:
            if not isinstance(message, dict):
                continue
            role = message.get("role", "user")
            if role == "system":
                if "parts" in message and isinstance(message["parts"], list):
                    system_parts.extend(message["parts"])
                else:
                    system_parts.extend(_to_parts(message.get("content", "")))
                continue

            gemini_role = "model" if role == "assistant" else role
            if "parts" in message and isinstance(message["parts"], list):
                parts = message["parts"]
            else:
                parts = _to_parts(message.get("content", ""))
            contents.append({"role": gemini_role, "parts": parts})

    system_instruction = {"parts": system_parts} if system_parts else None
    return contents, system_instruction


def _translate_tools(raw_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    function_declarations: list[dict[str, Any]] = []
    passthrough: list[dict[str, Any]] = []

    for tool in raw_tools:
        if not isinstance(tool, dict):
            continue
        if "functionDeclarations" in tool:
            passthrough.append(tool)
        elif tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            decl: dict[str, Any] = {"name": fn.get("name", "")}
            if fn.get("description") is not None:
                decl["description"] = fn["description"]
            if fn.get("parameters") is not None:
                decl["parameters"] = fn["parameters"]
            function_declarations.append(decl)
        else:
            passthrough.append(tool)

    translated = list(passthrough)
    if function_declarations:
        translated.append({"functionDeclarations": function_declarations})
    return translated


def _parse_candidate_parts(parts: Any) -> tuple[str, list[ToolCall]]:
    if not isinstance(parts, list):
        return "", []

    text_chunks: list[str] = []
    tool_calls: list[ToolCall] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("text"), str):
            text_chunks.append(part["text"])
        fc = part.get("functionCall")
        if isinstance(fc, dict):
            raw_args = fc.get("args")
            arguments = raw_args if isinstance(raw_args, dict) else {}
            tool_calls.append(
                ToolCall(
                    id=fc.get("id"),
                    name=str(fc.get("name") or ""),
                    arguments=arguments,
                )
            )
    return "".join(text_chunks), tool_calls


class GeminiProvider(BaseProvider):
    """Calls the Google Gemini generateContent REST endpoint."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        api_key = _resolve_api_key(request)
        base_url = _resolve_base_url(request)
        url = f"{base_url}/models/{request.model}:generateContent"

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        contents, system_instruction = _build_contents_and_system(request)
        generation_config: dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction
        if request.tools:
            translated_tools = _translate_tools(request.tools)
            if translated_tools:
                payload["tools"] = translated_tools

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
                f"Provider '{request.provider}' returned non-object JSON payload from {url}."
            )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderError(
                f"Provider '{request.provider}' response missing non-empty 'candidates' array."
            )

        first_candidate = candidates[0] if isinstance(candidates[0], dict) else {}
        content = first_candidate.get("content") or {}
        parts = content.get("parts") if isinstance(content, dict) else []
        text, tool_calls = _parse_candidate_parts(parts)

        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        total_tokens = int(usage.get("totalTokenCount") or (prompt_tokens + completion_tokens))

        cost = estimate_cost_usd(
            model=request.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider="gemini",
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
