"""Offline unit tests for AnthropicProvider using respx."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from benchpress.providers.anthropic import (
    ANTHROPIC_VERSION,
    AnthropicProvider,
)
from benchpress.providers.base import ProviderError
from benchpress.schema import ProviderRequest


async def test_text_response_and_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)

    request = ProviderRequest(
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        temperature=0.2,
        system_prompt="Be concise.",
        user_input="Say hello.",
    )

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "msg_01",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "text", "text": "world!"},
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 20},
                },
            )
        )
        provider = AnthropicProvider()
        response = await provider.complete(request)

    assert route.called
    sent_request = route.calls[0].request
    assert sent_request.headers["x-api-key"] == "sk-ant-test-key"
    assert sent_request.headers["anthropic-version"] == ANTHROPIC_VERSION
    assert sent_request.headers["content-type"] == "application/json"

    sent_payload = json.loads(sent_request.content)
    assert sent_payload == {
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "temperature": 0.2,
        "system": "Be concise.",
        "messages": [{"role": "user", "content": "Say hello."}],
    }

    assert response.text == "Hello world!"
    assert response.tool_calls == []
    assert response.prompt_tokens == 100
    assert response.completion_tokens == 20
    assert response.total_tokens == 120
    assert response.latency_ms >= 0.0
    assert response.estimated_cost_usd == pytest.approx(0.0006)
    assert response.cached is False
    assert response.raw["id"] == "msg_01"


async def test_tool_use_and_openai_tool_translation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTOM_ANT_KEY", "sk-custom")

    native_tool = {
        "name": "ping",
        "description": "Ping a service.",
        "input_schema": {"type": "object", "properties": {}},
    }
    openai_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }

    request = ProviderRequest(
        provider="anthropic",
        model="claude-3-5-haiku-20241022",
        max_tokens=256,
        api_key_env="CUSTOM_ANT_KEY",
        base_url="https://proxy.example.com/v1/",
        user_input=[
            {"role": "system", "content": "ignored inline system"},
            {"role": "user", "content": "Weather in NYC?"},
        ],
        tools=[openai_tool, native_tool],
    )

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post("https://proxy.example.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "msg_02",
                    "content": [
                        {"type": "text", "text": "Checking weather."},
                        {
                            "type": "tool_use",
                            "id": "toolu_123",
                            "name": "get_weather",
                            "input": {"city": "NYC"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_456",
                            "name": "ping",
                            "input": None,
                        },
                    ],
                    "usage": {"input_tokens": 50, "output_tokens": 25},
                },
            )
        )
        async with httpx.AsyncClient() as client:
            provider = AnthropicProvider(client=client)
            response = await provider.complete(request)

    assert route.called
    sent_payload = json.loads(route.calls[0].request.content)
    assert "system" not in sent_payload
    assert sent_payload["max_tokens"] == 256
    assert sent_payload["messages"] == [{"role": "user", "content": "Weather in NYC?"}]
    assert sent_payload["tools"] == [
        {
            "name": "get_weather",
            "description": "Get weather for a city.",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        native_tool,
    ]

    assert response.text == "Checking weather."
    assert len(response.tool_calls) == 2
    assert response.tool_calls[0].id == "toolu_123"
    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {"city": "NYC"}
    assert response.tool_calls[1].id == "toolu_456"
    assert response.tool_calls[1].name == "ping"
    assert response.tool_calls[1].arguments == {}
    assert response.total_tokens == 75
    assert response.estimated_cost_usd == pytest.approx(0.00014)


async def test_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    provider = AnthropicProvider()
    request = ProviderRequest(
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        user_input="Hello",
    )

    with respx.mock(assert_all_mocked=True), pytest.raises(
        ProviderError, match="ANTHROPIC_API_KEY"
    ) as exc_info:
        await provider.complete(request)

    assert exc_info.value.is_config_error is True


@pytest.mark.parametrize("status_code", [401, 429, 500])
async def test_http_errors_raise_provider_error(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    request = ProviderRequest(
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        user_input="Hello",
    )

    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(status_code, text=f"error {status_code}")
        )
        provider = AnthropicProvider()
        with pytest.raises(ProviderError, match=str(status_code)) as exc_info:
            await provider.complete(request)

    assert exc_info.value.is_config_error is False


async def test_network_timeout_and_malformed_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    provider = AnthropicProvider()
    request = ProviderRequest(
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        user_input="Hello",
    )

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post("https://api.anthropic.com/v1/messages")

        route.mock(side_effect=httpx.ReadTimeout("timed out"))
        with pytest.raises(ProviderError, match="timed out"):
            await provider.complete(request)

        route.mock(side_effect=httpx.ConnectError("connection refused"))
        with pytest.raises(ProviderError, match="HTTP error"):
            await provider.complete(request)

        route.mock(return_value=httpx.Response(200, text="not-json"))
        with pytest.raises(ProviderError, match="invalid JSON"):
            await provider.complete(request)

        route.mock(return_value=httpx.Response(200, json={"id": "msg_missing_content"}))
        with pytest.raises(ProviderError, match="content"):
            await provider.complete(request)


async def test_base_url_env_and_no_double_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://custom.anthropic.local/v1")

    request = ProviderRequest(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        user_input="ping",
    )

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post("https://custom.anthropic.local/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {"input_tokens": 5, "output_tokens": 5},
                },
            )
        )
        provider = AnthropicProvider()
        response = await provider.complete(request)

    assert route.called
    assert response.text == "ok"
    assert response.total_tokens == 10
