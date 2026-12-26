"""Machine-readable JSON reporter for AI coding agents and CI pipelines."""

from __future__ import annotations

import json
from typing import Any

from benchpress import __version__
from benchpress.schema import CaseResult, SuiteResult


def _serialize_case(case: CaseResult) -> dict[str, Any]:
    data = case.model_dump(mode="json")
    if isinstance(data.get("response"), dict):
        data["response"].pop("raw", None)
    return data


def _serialize_suite(result: SuiteResult) -> dict[str, Any]:
    return {
        "suite_name": result.suite_name,
        "provider": result.provider,
        "model": result.model,
        "source_path": str(result.source_path),
        "all_passed": result.all_passed,
        "passed_count": result.passed_count,
        "failed_count": result.failed_count,
        "pass_rate": round(result.pass_rate, 6),
        "avg_latency_ms": round(result.avg_latency_ms, 2),
        "total_tokens": result.total_tokens,
        "total_cost_usd": result.total_cost_usd,
        "cache_hits": result.cache_hits,
        "cases": [_serialize_case(case) for case in result.cases],
    }


def render_json_report(results: list[SuiteResult]) -> str:
    """Serialize one or more SuiteResult objects into clean, lean JSON."""
    total_cases = sum(len(result.cases) for result in results)
    passed = sum(result.passed_count for result in results)
    failed = sum(result.failed_count for result in results)
    total_tokens = sum(result.total_tokens for result in results)
    cache_hits = sum(result.cache_hits for result in results)
    costs = [r.total_cost_usd for r in results if r.total_cost_usd is not None]
    total_cost_usd = round(sum(costs), 8) if costs else None

    payload: dict[str, Any] = {
        "version": __version__,
        "all_passed": all(result.all_passed for result in results),
        "summary": {
            "suites": len(results),
            "total_cases": total_cases,
            "passed": passed,
            "failed": failed,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost_usd,
            "cache_hits": cache_hits,
        },
        "suites": [_serialize_suite(result) for result in results],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
