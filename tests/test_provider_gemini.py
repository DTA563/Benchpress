"""Offline unit tests for GeminiProvider using respx."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from benchpress.providers.base import ProviderError
from benchpress.providers.gemini import GeminiProvider
from benchpress.schema import ProviderRequest

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
)


def _clear_gemini_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)


async def test_text_response_and_payload_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    response_body = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Hello, "}, {"text": "world!"}],
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 12,
            "candidatesTokenCount": 8,
            "totalTokenCount": 20,
        },
    }

    with respx.mock(assert_all_mocked=True) as mock:
        route = mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=response_body))

        provider = GeminiProvider()
        req = ProviderRequest(
            provider="gemini",
            model="gemini-2.5-flash",
            system_prompt="Be concise.",
            user_input="Say hello.",
            temperature=0.3,
            max_tokens=64,
        )
        res = await provider.complete(req)

    assert route.called
    sent_request = route.calls[0].request
    assert str(sent_request.url) == GEMINI_URL
    assert "key=" not in str(sent_request.url)
    assert sent_request.headers["x-goog-api-key"] == "test-gemini-key"

    sent_payload = json.loads(sent_request.content)
    assert sent_payload == {
        "contents": [{"role": "user", "parts": [{"text": "Say hello."}]}],
        "systemInstruction": {"parts": [{"text": "Be concise."}]},
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 64},
    }

    assert res.text == "Hello, world!"
    assert res.tool_calls == []
    assert res.prompt_tokens == 12
    assert res.completion_tokens == 8
    assert res.total_tokens == 20
    assert res.estimated_cost_usd == pytest.approx((12 * 0.15 + 8 * 0.60) / 1_000_000.0)
    assert res.latency_ms >= 0.0
    assert res.cached is False
    assert res.raw == response_body


async def test_multiturn_assistant_role_mapping_and_optional_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    response_body = {
        "candidates": [{"content": {"parts": [{"text": "4"}]}}],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
        },
    }

    with respx.mock(assert_all_mocked=True) as mock:
        route = mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=response_body))

        provider = GeminiProvider()
        req = ProviderRequest(
            provider="gemini",
            model="gemini-2.5-flash",
            user_input=[
                {"role": "system", "content": "Math tutor."},
                {"role": "user", "content": "What is 1+1?"},
                {"role": "assistant", "content": "2"},
                {"role": "user", "content": "And 2+2?"},
            ],
        )
        res = await provider.complete(req)

    sent_payload = json.loads(route.calls[0].request.content)
    assert sent_payload["systemInstruction"] == {"parts": [{"text": "Math tutor."}]}
    assert sent_payload["contents"] == [
        {"role": "user", "parts": [{"text": "What is 1+1?"}]},
        {"role": "model", "parts": [{"text": "2"}]},
        {"role": "user", "parts": [{"text": "And 2+2?"}]},
    ]
    assert sent_payload["generationConfig"] == {"temperature": 0.0}
    assert res.text == "4"
    assert res.total_tokens == 15


async def test_function_call_and_openai_tool_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    response_body = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_weather",
                                "args": {"city": "Tokyo", "unit": "celsius"},
                            }
                        },
                        {
                            "functionCall": {
                                "name": "get_time",
                            }
                        },
                    ]
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 30,
            "candidatesTokenCount": 14,
            "totalTokenCount": 44,
        },
    }

    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Return current time.",
            },
        },
    ]

    with respx.mock(assert_all_mocked=True) as mock:
        route = mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=response_body))

        provider = GeminiProvider()
        req = ProviderRequest(
            provider="gemini",
            model="gemini-2.5-flash",
            user_input="Weather and time in Tokyo?",
            tools=openai_tools,
        )
        res = await provider.complete(req)

    sent_payload = json.loads(route.calls[0].request.content)
    assert sent_payload["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "get_weather",
                    "description": "Lookup weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
                {
                    "name": "get_time",
                    "description": "Return current time.",
                },
            ]
        }
    ]
    assert res.text == ""
    assert len(res.tool_calls) == 2
    assert res.tool_calls[0].name == "get_weather"
    assert res.tool_calls[0].arguments == {"city": "Tokyo", "unit": "celsius"}
    assert res.tool_calls[1].name == "get_time"
    assert res.tool_calls[1].arguments == {}


async def test_native_function_declarations_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    native_tools = [
        {
            "functionDeclarations": [
                {
                    "name": "ping",
                    "description": "Ping host",
                    "parameters": {"type": "object", "properties": {}},
                }
            ]
        }
    ]

    with respx.mock(assert_all_mocked=True) as mock:
        route = mock.post(GEMINI_URL).mock(
            return_value=httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            )
        )

        provider = GeminiProvider()
        req = ProviderRequest(
            provider="gemini",
            model="gemini-2.5-flash",
            user_input="ping",
            tools=native_tools,
        )
        await provider.complete(req)

    sent_payload = json.loads(route.calls[0].request.content)
    assert sent_payload["tools"] == native_tools


async def test_google_api_key_fallback_and_custom_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "fallback-google-key")
    monkeypatch.setenv("GEMINI_BASE_URL", "https://proxy.example.com/gemini/v1beta/")

    expected_url = "https://proxy.example.com/gemini/v1beta/models/gemini-2.5-flash:generateContent"

    with respx.mock(assert_all_mocked=True) as mock:
        route = mock.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "hi"}]}}]},
            )
        )

        provider = GeminiProvider()
        req = ProviderRequest(
            provider="gemini",
            model="gemini-2.5-flash",
            user_input="hi",
        )
        res = await provider.complete(req)

    assert route.calls[0].request.headers["x-goog-api-key"] == "fallback-google-key"
    assert res.text == "hi"


async def test_explicit_api_key_env_and_injected_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "should-not-use")
    monkeypatch.setenv("CUSTOM_GEMINI_TOKEN", "custom-secret")

    custom_url = "https://custom.example.com/v1beta/models/gemini-2.0-flash:generateContent"

    with respx.mock(assert_all_mocked=True) as mock:
        route = mock.post(custom_url).mock(
            return_value=httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            )
        )

        async with httpx.AsyncClient() as client:
            provider = GeminiProvider(client=client)
            req = ProviderRequest(
                provider="gemini",
                model="gemini-2.0-flash",
                user_input="test",
                api_key_env="CUSTOM_GEMINI_TOKEN",
                base_url="https://custom.example.com/v1beta/",
            )
            res = await provider.complete(req)

    assert route.calls[0].request.headers["x-goog-api-key"] == "custom-secret"
    assert res.text == "ok"


async def test_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_gemini_env(monkeypatch)
    provider = GeminiProvider()
    req = ProviderRequest(provider="gemini", model="gemini-2.5-flash", user_input="hi")

    with pytest.raises(ProviderError, match="GEMINI_API_KEY") as exc_info:
        await provider.complete(req)
    assert exc_info.value.is_config_error is True

    req_explicit = ProviderRequest(
        provider="gemini",
        model="gemini-2.5-flash",
        user_input="hi",
        api_key_env="MISSING_CUSTOM_KEY",
    )
    with pytest.raises(ProviderError, match="MISSING_CUSTOM_KEY") as exc_explicit:
        await provider.complete(req_explicit)
    assert exc_explicit.value.is_config_error is True


@pytest.mark.parametrize("payload", [{}, {"candidates": []}])
async def test_empty_or_missing_candidates_raises_provider_error(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    with respx.mock(assert_all_mocked=True) as mock:
        mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=payload))

        provider = GeminiProvider()
        req = ProviderRequest(provider="gemini", model="gemini-2.5-flash", user_input="hi")
        with pytest.raises(ProviderError, match="candidates") as exc_info:
            await provider.complete(req)

    assert exc_info.value.is_config_error is False


@pytest.mark.parametrize("status_code", [400, 429, 500])
async def test_http_error_statuses_raise_provider_error(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    with respx.mock(assert_all_mocked=True) as mock:
        mock.post(GEMINI_URL).mock(
            return_value=httpx.Response(status_code, text=f"error {status_code}")
        )

        provider = GeminiProvider()
        req = ProviderRequest(provider="gemini", model="gemini-2.5-flash", user_input="hi")
        with pytest.raises(ProviderError, match=f"HTTP {status_code}"):
            await provider.complete(req)


async def test_timeout_network_and_malformed_json_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_gemini_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    provider = GeminiProvider()
    req = ProviderRequest(provider="gemini", model="gemini-2.5-flash", user_input="hi")

    with respx.mock(assert_all_mocked=True) as mock:
        mock.post(GEMINI_URL).mock(side_effect=httpx.ReadTimeout("timed out"))
        with pytest.raises(ProviderError, match="timed out"):
            await provider.complete(req)

    with respx.mock(assert_all_mocked=True) as mock:
        mock.post(GEMINI_URL).mock(side_effect=httpx.ConnectError("connection refused"))
        with pytest.raises(ProviderError, match="HTTP error"):
            await provider.complete(req)

    with respx.mock(assert_all_mocked=True) as mock:
        mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, text="not-json"))
        with pytest.raises(ProviderError, match="invalid JSON"):
            await provider.complete(req)

    with respx.mock(assert_all_mocked=True) as mock:
        mock.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=["unexpected"]))
        with pytest.raises(ProviderError, match="non-object JSON"):
            await provider.complete(req)
