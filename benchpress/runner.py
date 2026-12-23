"""Async suite execution orchestrator with SQLite caching and concurrency limits."""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel

from benchpress.assertions import evaluate_assertion
from benchpress.cache import SQLiteCache, compute_cache_key
from benchpress.providers import get_provider
from benchpress.providers.base import BaseProvider, ProviderError
from benchpress.schema import (
    CaseResult,
    LoadedSuite,
    ProviderRequest,
    SuiteResult,
    TestCaseSpec,
)


class RunOptions(BaseModel):
    """Runtime execution flags for a Benchpress suite run."""

    jobs: int = 5
    cached_only: bool = False
    no_cache: bool = False
    state_dir: Path = Path(".benchpress")


def _build_request(loaded: LoadedSuite, case: TestCaseSpec) -> ProviderRequest:
    spec = loaded.spec
    system_prompt = loaded.resolved_case_prompts.get(case.id, loaded.resolved_system_prompt)
    return ProviderRequest(
        provider=spec.provider,
        model=spec.model,
        temperature=case.temperature if case.temperature is not None else spec.temperature,
        system_prompt=system_prompt,
        user_input=case.input,
        max_tokens=case.max_tokens if case.max_tokens is not None else spec.max_tokens,
        tools=loaded.resolved_tools,
        base_url=spec.base_url,
        api_key_env=spec.api_key_env,
        timeout_seconds=spec.timeout_seconds,
    )


async def run_suite(
    loaded: LoadedSuite,
    options: RunOptions,
    *,
    provider: BaseProvider | None = None,
    cache: SQLiteCache | None = None,
) -> SuiteResult:
    """Execute all cases in a loaded suite concurrently and return aggregated results."""
    owns_cache = cache is None and not options.no_cache
    active_cache = cache
    if owns_cache:
        active_cache = SQLiteCache(options.state_dir / "cache.db")

    active_provider = provider if provider is not None else get_provider(loaded.spec.provider)
    semaphore = asyncio.Semaphore(max(1, options.jobs))

    async def _run_case(case: TestCaseSpec) -> CaseResult:
        request = _build_request(loaded, case)
        cache_key = compute_cache_key(request)
        response = None

        if active_cache is not None and not options.no_cache:
            response = await active_cache.aget(cache_key)

        if response is None:
            if options.cached_only:
                return CaseResult(
                    case_id=case.id,
                    passed=False,
                    error="Cache miss in offline (--cached) mode.",
                    cache_key=cache_key,
                )

            async with semaphore:
                try:
                    response = await active_provider.complete(request)
                except ProviderError as exc:
                    if exc.is_config_error:
                        raise
                    return CaseResult(
                        case_id=case.id,
                        passed=False,
                        error=str(exc),
                        cache_key=cache_key,
                    )

            if active_cache is not None and not options.no_cache:
                await active_cache.aset(
                    cache_key,
                    response,
                    provider=request.provider,
                    model=request.model,
                )

        assertion_results = [
            evaluate_assertion(assertion, response, loaded.suite_dir)
            for assertion in case.assertions
        ]
        passed = all(result.passed for result in assertion_results)
        return CaseResult(
            case_id=case.id,
            passed=passed,
            response=response,
            assertions=assertion_results,
            cache_key=cache_key,
        )

    try:
        case_results = await asyncio.gather(*(_run_case(case) for case in loaded.spec.cases))
    finally:
        if owns_cache and active_cache is not None:
            active_cache.close()

    return SuiteResult(
        suite_name=loaded.spec.name,
        provider=loaded.spec.provider,
        model=loaded.spec.model,
        source_path=loaded.source_path,
        cases=list(case_results),
    )
