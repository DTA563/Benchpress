"""Offline respx unit tests for OpenAICompatProvider and local pricing."""

from __future__ import annotations

import httpx
import pytest
import respx

from benchpress.pricing import estimate_cost_usd
from benchpress.providers import get_provider
from benchpress.providers.base import ProviderError
from benchpress.providers.openai_compat import OpenAICompatProvider
from benchpress.schema import ProviderRequest


def test_pricing_estimator() -> None:
    assert estimate_cost_usd("llama3.2", 1000, 500, provider="ollama") == 0.0
    cost = estimate_cost_usd("gpt-4o-mini", 1000, 500, provider="openai")
    assert cost is not None
    # (1000 * 0.15 + 500 * 0.60) / 1_000_000 = 0.00045
    assert cost == pytest.approx(0.00045)
    assert estimate_cost_usd("gpt-4o-mini-2024-07-18", 1000, 500) == pytest.approx(0.00045)
    assert estimate_cost_usd("unknown-custom-model", 100, 100) is None


async def test_openai_complete_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    req = ProviderRequest(
        provider="openai",
        model="gpt-4o-mini",
        temperature=0.0,
        system_prompt="Return JSON.",
        user_input="Hello",
    )

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"intent": "billing_refund"}',
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 42,
                        "total_tokens": 142,
                    },
                },
            )
        )
        provider = OpenAICompatProvider()
        resp = await provider.complete(req)

    assert route.called
    sent_request = route.calls[0].request
    assert sent_request.headers["authorization"] == "Bearer sk-test-123"
    assert resp.text == '{"intent": "billing_refund"}'
    assert resp.prompt_tokens == 100
    assert resp.completion_tokens == 42
    assert resp.total_tokens == 142
    assert resp.latency_ms >= 0.0
    assert resp.cached is False
    assert resp.estimated_cost_usd is not None


async def test_ollama_no_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    req = ProviderRequest(
        provider="ollama",
        model="llama3.2",
        user_input="Ping",
    )

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post("http://localhost:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "Pong"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                },
            )
        )
        resp = await OpenAICompatProvider().complete(req)

    assert route.called
    assert "authorization" not in route.calls[0].request.headers
    assert resp.text == "Pong"
    assert resp.estimated_cost_usd == 0.0


async def test_openai_tool_calls_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    req = ProviderRequest(provider="openai", model="gpt-4o-mini", user_input="Refund #9921")

    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "issue_refund",
                                            "arguments": '{"order_id": "9921"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                },
            )
        )
        resp = await OpenAICompatProvider().complete(req)

    assert resp.text == ""
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "issue_refund"
    assert resp.tool_calls[0].arguments == {"order_id": "9921"}


async def test_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    req = ProviderRequest(provider="openai", model="gpt-4o-mini", user_input="Hi")
    with pytest.raises(ProviderError, match="OPENAI_API_KEY") as exc_info:
        await OpenAICompatProvider().complete(req)
    assert exc_info.value.is_config_error is True


@pytest.mark.parametrize("status_code", [401, 429, 500])
async def test_http_errors_raise_provider_error(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    req = ProviderRequest(provider="openai", model="gpt-4o-mini", user_input="Hi")

    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(status_code, text="boom")
        )
        with pytest.raises(ProviderError, match=f"HTTP {status_code}"):
            await OpenAICompatProvider().complete(req)


def test_get_provider_unknown_raises_config_error() -> None:
    with pytest.raises(ProviderError, match="Unsupported provider") as exc_info:
        get_provider("unknown_provider")
    assert exc_info.value.is_config_error is True
