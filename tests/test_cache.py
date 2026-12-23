"""Tests for content-addressed SHA-256 cache keying and SQLite cache storage."""

from __future__ import annotations

import asyncio
from pathlib import Path

from benchpress.cache import SQLiteCache, compute_cache_key
from benchpress.loader import load_suite
from benchpress.schema import ProviderRequest, ProviderResponse


def _make_request(**overrides: object) -> ProviderRequest:
    base = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0.0,
        "system_prompt": "You are a concise assistant.",
        "user_input": "Classify order #9921.",
        "base_url": "https://api.openai.com/v1",
    }
    base.update(overrides)
    return ProviderRequest(**base)


def test_cache_roundtrip_sets_cached_flag(tmp_path: Path) -> None:
    db_path = tmp_path / ".benchpress" / "cache.db"
    req = _make_request()
    key = compute_cache_key(req)
    resp = ProviderResponse(
        text='{"intent": "billing_refund"}',
        prompt_tokens=20,
        completion_tokens=10,
        total_tokens=30,
        latency_ms=123.4,
        estimated_cost_usd=0.00001,
        cached=False,
    )

    with SQLiteCache(db_path) as cache:
        assert cache.get(key) is None
        cache.set(key, resp, provider=req.provider, model=req.model)
        hit = cache.get(key)
        assert hit is not None
        assert hit.cached is True
        assert hit.text == resp.text
        assert hit.total_tokens == 30


def test_single_character_prompt_file_edit_invalidates_cache_key(tmp_path: Path) -> None:
    prompt_file = tmp_path / "system.md"
    prompt_file.write_text("Return JSON with intent.", encoding="utf-8")
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        """
name: "Cache Invariant"
provider: "openai"
model: "gpt-4o-mini"
temperature: 0.0
system_prompt_file: "system.md"
cases:
  - id: "c1"
    input: "Refund please"
""",
        encoding="utf-8",
    )

    loaded_v1 = load_suite(suite_file)
    req_v1 = _make_request(system_prompt=loaded_v1.resolved_system_prompt)
    key_v1 = compute_cache_key(req_v1)

    with SQLiteCache(tmp_path / "cache.db") as cache:
        cache.set(key_v1, ProviderResponse(text="ok", total_tokens=5))
        assert cache.get(key_v1) is not None

        # Change exactly one character ('.' -> '!')
        prompt_file.write_text("Return JSON with intent!", encoding="utf-8")
        loaded_v2 = load_suite(suite_file)
        req_v2 = _make_request(system_prompt=loaded_v2.resolved_system_prompt)
        key_v2 = compute_cache_key(req_v2)

        assert key_v1 != key_v2
        assert cache.get(key_v2) is None


def test_cache_key_sensitive_to_model_temperature_and_input() -> None:
    base = compute_cache_key(_make_request())
    assert compute_cache_key(_make_request(model="gpt-4o")) != base
    assert compute_cache_key(_make_request(temperature=0.2)) != base
    assert compute_cache_key(_make_request(user_input="Different input")) != base
    assert compute_cache_key(_make_request(provider="ollama")) != base


async def test_async_concurrent_writes(tmp_path: Path) -> None:
    with SQLiteCache(tmp_path / "async_cache.db") as cache:
        requests = [_make_request(user_input=f"case {i}") for i in range(12)]
        keys = [compute_cache_key(r) for r in requests]

        await asyncio.gather(
            *(
                cache.aset(k, ProviderResponse(text=f"out-{i}", total_tokens=i))
                for i, k in enumerate(keys)
            )
        )

        results = await asyncio.gather(*(cache.aget(k) for k in keys))
        assert all(r is not None and r.cached for r in results)
        assert [r.text for r in results if r is not None] == [f"out-{i}" for i in range(12)]
