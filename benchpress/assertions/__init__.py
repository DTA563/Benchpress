"""Assertion registry and dispatcher."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from benchpress.assertions import builtins
from benchpress.assertions.python_plugin import eval_python_assertion
from benchpress.assertions.tool_called import eval_tool_called
from benchpress.schema import AssertionResult, AssertionSpec, ProviderResponse

AssertionEvaluator = Callable[[AssertionSpec, ProviderResponse, Path], AssertionResult]

ASSERTION_REGISTRY: dict[str, AssertionEvaluator] = {
    "json_schema": builtins.eval_json_schema,
    "json_path": builtins.eval_json_path,
    "regex": builtins.eval_regex,
    "contains": builtins.eval_contains,
    "not_contains": builtins.eval_not_contains,
    "max_tokens": builtins.eval_max_tokens,
    "max_latency_ms": builtins.eval_max_latency_ms,
    "max_cost_usd": builtins.eval_max_cost_usd,
    "tool_called": eval_tool_called,
    "python": eval_python_assertion,
}


def evaluate_assertion(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Dispatch a single AssertionSpec to its registered evaluator."""
    evaluator = ASSERTION_REGISTRY.get(spec.type)
    if evaluator is None:
        return AssertionResult(
            assertion_type=spec.type,
            passed=False,
            message=f"Unsupported assertion type: '{spec.type}'",
        )
    return evaluator(spec, response, suite_dir)
