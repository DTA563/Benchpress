"""Optional cached LLM-as-a-judge rubric assertion evaluator (Phase 3 v0.3)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from benchpress.assertions.base import parse_json_output
from benchpress.cache import SQLiteCache, compute_cache_key
from benchpress.providers import get_provider
from benchpress.providers.base import BaseProvider, ProviderError
from benchpress.schema import (
    AssertionResult,
    AssertionSpec,
    ProviderRequest,
    ProviderResponse,
)

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial evaluation judge. "
    "Evaluate the candidate model output against the provided rubric and user input. "
    'Respond ONLY with a valid JSON object: {"pass": true|false, "reason": "<concise reason>"}.'
)


def _format_judge_prompt(
    case_input: str | list[dict[str, Any]],
    response: ProviderResponse,
    rubric: str,
) -> str:
    rendered_input = (
        case_input if isinstance(case_input, str) else json.dumps(case_input, ensure_ascii=False)
    )
    parts = [
        "### Rubric",
        rubric.strip(),
        "",
        "### User Input",
        rendered_input,
        "",
        "### Candidate Output",
        response.text,
    ]
    if response.tool_calls:
        rendered_calls = json.dumps(
            [tc.model_dump(mode="json") for tc in response.tool_calls],
            ensure_ascii=False,
        )
        parts.extend(["", "### Candidate Tool Calls", rendered_calls])
    return "\n".join(parts)


async def eval_llm_judge(
    spec: AssertionSpec,
    response: ProviderResponse,
    *,
    case_input: str | list[dict[str, Any]],
    default_provider: str,
    default_model: str,
    default_base_url: str | None = None,
    default_api_key_env: str | None = None,
    timeout_seconds: float = 60.0,
    cached_only: bool = False,
    no_cache: bool = False,
    cache: SQLiteCache | None = None,
    provider: BaseProvider | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> AssertionResult:
    """Evaluate a candidate response against a rubric using a cached LLM judge call."""
    judge_provider_name = spec.provider or default_provider
    judge_model = spec.model or default_model
    judge_label = f"{judge_provider_name}/{judge_model}"
    judge_temperature = 0.0 if spec.temperature is None else spec.temperature

    if spec.provider:
        judge_base_url = spec.base_url
        judge_api_key_env = spec.api_key_env
    else:
        judge_base_url = spec.base_url or default_base_url
        judge_api_key_env = spec.api_key_env or default_api_key_env

    judge_request = ProviderRequest(
        provider=judge_provider_name,
        model=judge_model,
        temperature=judge_temperature,
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_input=_format_judge_prompt(case_input, response, spec.rubric or ""),
        base_url=judge_base_url,
        api_key_env=judge_api_key_env,
        timeout_seconds=timeout_seconds,
    )

    cache_key = compute_cache_key(judge_request)
    judge_response: ProviderResponse | None = None

    if cache is not None and not no_cache:
        judge_response = await cache.aget(cache_key)

    if judge_response is None:
        if cached_only:
            return AssertionResult(
                assertion_type="llm_judge",
                passed=False,
                target=judge_label,
                message="Judge cache miss in offline (--cached) mode.",
            )

        active_judge = provider if provider is not None else get_provider(judge_provider_name)
        try:
            if semaphore is not None:
                async with semaphore:
                    judge_response = await active_judge.complete(judge_request)
            else:
                judge_response = await active_judge.complete(judge_request)
        except ProviderError as exc:
            if exc.is_config_error:
                raise
            return AssertionResult(
                assertion_type="llm_judge",
                passed=False,
                target=judge_label,
                message=f"Judge provider error: {exc}",
            )

        if cache is not None and not no_cache:
            await cache.aset(
                cache_key,
                judge_response,
                provider=judge_request.provider,
                model=judge_request.model,
            )

    verdict, parse_err = parse_json_output(judge_response.text, strip_markdown_fences=True)
    if parse_err is not None:
        return AssertionResult(
            assertion_type="llm_judge",
            passed=False,
            target=judge_label,
            message=f"Judge returned invalid JSON verdict: {parse_err}",
            actual=judge_response.text[:160],
        )

    if not isinstance(verdict, dict) or not isinstance(verdict.get("pass"), bool):
        return AssertionResult(
            assertion_type="llm_judge",
            passed=False,
            target=judge_label,
            message='Judge verdict JSON must contain a boolean "pass" field.',
            actual=judge_response.text[:160],
        )

    passed: bool = verdict["pass"]
    raw_reason = verdict.get("reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else (
        "Judge verdict passed." if passed else "Judge verdict failed."
    )

    return AssertionResult(
        assertion_type="llm_judge",
        passed=passed,
        target=judge_label,
        message=reason,
        expected="pass=true",
        actual=None if passed else f"pass=false: {reason}",
    )
