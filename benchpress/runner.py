"""Async suite and matrix execution orchestrator with SQLite caching and concurrency limits."""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel

from benchpress.assertions import evaluate_assertion
from benchpress.assertions.llm_judge import eval_llm_judge
from benchpress.cache import SQLiteCache, compute_cache_key
from benchpress.providers import get_provider
from benchpress.providers.base import BaseProvider, ProviderError
from benchpress.schema import (
    AssertionResult,
    CaseResult,
    LoadedSuite,
    ModelTarget,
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


def _build_request(
    loaded: LoadedSuite,
    case: TestCaseSpec,
    target: ModelTarget | None = None,
) -> ProviderRequest:
    spec = loaded.spec
    resolved = target if target is not None else spec.resolved_targets()[0]
    provider_name = resolved.provider or ""
    base_temp = resolved.temperature if resolved.temperature is not None else spec.temperature
    base_max_tokens = (
        resolved.max_tokens if resolved.max_tokens is not None else spec.max_tokens
    )
    system_prompt = loaded.resolved_case_prompts.get(case.id, loaded.resolved_system_prompt)
    return ProviderRequest(
        provider=provider_name,
        model=resolved.model,
        temperature=case.temperature if case.temperature is not None else base_temp,
        system_prompt=system_prompt,
        user_input=case.input,
        max_tokens=case.max_tokens if case.max_tokens is not None else base_max_tokens,
        tools=loaded.resolved_tools,
        base_url=resolved.base_url,
        api_key_env=resolved.api_key_env,
        timeout_seconds=spec.timeout_seconds,
    )


async def run_suite(
    loaded: LoadedSuite,
    options: RunOptions,
    *,
    provider: BaseProvider | None = None,
    cache: SQLiteCache | None = None,
    judge_provider: BaseProvider | None = None,
) -> SuiteResult:
    """Execute all cases in a loaded suite concurrently and return aggregated results."""
    target = loaded.spec.resolved_targets()[0]
    provider_name = target.provider or ""

    owns_cache = cache is None and not options.no_cache
    active_cache = cache
    if owns_cache:
        active_cache = SQLiteCache(options.state_dir / "cache.db")

    active_provider = provider if provider is not None else get_provider(provider_name)
    semaphore = asyncio.Semaphore(max(1, options.jobs))

    async def _run_case(case: TestCaseSpec) -> CaseResult:
        request = _build_request(loaded, case, target=target)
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

        assertion_results: list[AssertionResult] = []
        for assertion in case.assertions:
            if assertion.type == "llm_judge":
                res = await eval_llm_judge(
                    assertion,
                    response,
                    case_input=case.input,
                    default_provider=provider_name,
                    default_model=target.model,
                    default_base_url=target.base_url,
                    default_api_key_env=target.api_key_env,
                    timeout_seconds=loaded.spec.timeout_seconds,
                    cached_only=options.cached_only,
                    no_cache=options.no_cache,
                    cache=active_cache,
                    provider=judge_provider,
                    semaphore=semaphore,
                )
            else:
                res = evaluate_assertion(assertion, response, loaded.suite_dir)
            assertion_results.append(res)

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
        provider=provider_name,
        model=target.model,
        source_path=loaded.source_path,
        cases=list(case_results),
    )


async def run_suite_matrix(
    loaded: LoadedSuite,
    options: RunOptions,
    *,
    providers: dict[str, BaseProvider] | None = None,
    cache: SQLiteCache | None = None,
    judge_provider: BaseProvider | None = None,
) -> list[SuiteResult]:
    """Execute a suite concurrently across all configured matrix targets."""
    targets = loaded.spec.resolved_targets()
    owns_cache = cache is None and not options.no_cache
    active_cache = cache
    if owns_cache:
        active_cache = SQLiteCache(options.state_dir / "cache.db")

    async def _run_target(target: ModelTarget) -> SuiteResult:
        provider_name = target.provider or ""
        target_spec = loaded.spec.model_copy(
            update={
                "provider": provider_name,
                "model": target.model,
                "models": None,
                "temperature": (
                    target.temperature
                    if target.temperature is not None
                    else loaded.spec.temperature
                ),
                "max_tokens": (
                    target.max_tokens
                    if target.max_tokens is not None
                    else loaded.spec.max_tokens
                ),
                "base_url": target.base_url,
                "api_key_env": target.api_key_env,
            }
        )
        target_loaded = loaded.model_copy(update={"spec": target_spec})
        target_provider = None
        if providers is not None:
            target_provider = (
                providers.get(f"{provider_name}/{target.model}")
                or providers.get(provider_name)
            )
        return await run_suite(
            target_loaded,
            options,
            provider=target_provider,
            cache=active_cache,
            judge_provider=judge_provider,
        )

    try:
        results = await asyncio.gather(*(_run_target(target) for target in targets))
    finally:
        if owns_cache and active_cache is not None:
            active_cache.close()

    return list(results)
