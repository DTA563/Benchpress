"""Deterministic assertion evaluator for LLM tool/function calls."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from benchpress.schema import AssertionResult, ProviderResponse


def _values_equal(expected: Any, actual: Any) -> bool:
    """Compare JSON-like values strictly without treating bool as int."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected is actual
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            return False
        return all(_values_equal(expected[k], actual[k]) for k in expected)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return False
        return all(_values_equal(e, a) for e, a in zip(expected, actual, strict=True))
    return bool(expected == actual)


def _match_list_subset(expected: list[Any], actual: list[Any]) -> bool:
    """Check whether each expected element matches a distinct actual element."""
    if len(expected) > len(actual):
        return False

    candidates = [
        [idx for idx, act in enumerate(actual) if _is_subset(exp, act)]
        for exp in expected
    ]
    if any(not opts for opts in candidates):
        return False

    # Backtracking bipartite match (prioritizing most-constrained elements)
    order = sorted(range(len(expected)), key=lambda i: len(candidates[i]))
    used: set[int] = set()

    def _assign(pos: int) -> bool:
        if pos == len(order):
            return True
        item_idx = order[pos]
        for actual_idx in candidates[item_idx]:
            if actual_idx in used:
                continue
            used.add(actual_idx)
            if _assign(pos + 1):
                return True
            used.remove(actual_idx)
        return False

    return _assign(0)


def _is_subset(expected: Any, actual: Any) -> bool:
    """Recursively check whether expected is a deep subset of actual."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and _is_subset(val, actual[key]) for key, val in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        return _match_list_subset(expected, actual)
    return _values_equal(expected, actual)


def eval_tool_called(
    spec: Any, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Assert that a named tool call was (or was not) emitted with expected constraints."""
    del suite_dir

    name: str | None = getattr(spec, "name", None)
    if not name or not isinstance(name, str):
        return AssertionResult(
            assertion_type="tool_called",
            passed=False,
            target=str(name) if name is not None else None,
            message="tool_called assertion requires a non-empty 'name'.",
        )

    raw_called = getattr(spec, "called", True)
    called: bool = True if raw_called is None else bool(raw_called)
    arguments: dict[str, Any] | None = getattr(spec, "arguments", None)
    arguments_subset: dict[str, Any] | None = getattr(spec, "arguments_subset", None)
    min_calls: int | None = getattr(spec, "min_calls", None)
    max_calls: int | None = getattr(spec, "max_calls", None)

    matching = [tc for tc in response.tool_calls if tc.name == name]
    count = len(matching)

    if not called:
        if count == 0:
            return AssertionResult(
                assertion_type="tool_called",
                passed=True,
                target=name,
                message=f"Tool `{name}` was not called as expected.",
                expected="not called",
                actual=0,
            )
        return AssertionResult(
            assertion_type="tool_called",
            passed=False,
            target=name,
            message=f"Tool `{name}` should not have been called, but was called {count} time(s).",
            expected="not called",
            actual=f"{count} call(s)",
        )

    if count == 0:
        expected_desc = (
            f">= {min_calls} call(s)" if min_calls is not None and min_calls > 1 else "called"
        )
        actual_tools = [tc.name for tc in response.tool_calls]
        return AssertionResult(
            assertion_type="tool_called",
            passed=False,
            target=name,
            message=f"Expected tool `{name}` to be called, but it was not.",
            expected=expected_desc,
            actual=actual_tools if actual_tools else "0 calls",
        )

    if min_calls is not None and count < min_calls:
        return AssertionResult(
            assertion_type="tool_called",
            passed=False,
            target=name,
            message=f"Tool `{name}` called {count} time(s), expected at least {min_calls}.",
            expected=f">= {min_calls} call(s)",
            actual=f"{count} call(s)",
        )

    if max_calls is not None and count > max_calls:
        return AssertionResult(
            assertion_type="tool_called",
            passed=False,
            target=name,
            message=f"Tool `{name}` called {count} time(s), expected at most {max_calls}.",
            expected=f"<= {max_calls} call(s)",
            actual=f"{count} call(s)",
        )

    filtered = matching

    if arguments is not None:
        filtered = [tc for tc in filtered if _values_equal(arguments, tc.arguments)]
        if not filtered:
            actual_args = (
                matching[0].arguments if count == 1 else [tc.arguments for tc in matching]
            )
            return AssertionResult(
                assertion_type="tool_called",
                passed=False,
                target=name,
                message=f"Tool `{name}` arguments did not match expected dict exactly.",
                expected=arguments,
                actual=actual_args,
            )

    if arguments_subset is not None:
        subset_matches = [
            tc for tc in filtered if _is_subset(arguments_subset, tc.arguments)
        ]
        if not subset_matches:
            actual_args = (
                filtered[0].arguments
                if len(filtered) == 1
                else [tc.arguments for tc in filtered]
            )
            return AssertionResult(
                assertion_type="tool_called",
                passed=False,
                target=name,
                message=f"Tool `{name}` arguments did not contain expected subset.",
                expected=arguments_subset,
                actual=actual_args,
            )

    return AssertionResult(
        assertion_type="tool_called",
        passed=True,
        target=name,
        message=f"Tool `{name}` assertion passed ({count} call(s)).",
    )
