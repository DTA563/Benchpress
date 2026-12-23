"""Built-in deterministic assertion evaluators (Phase 1 v0.1)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from jsonpath_ng import parse as jsonpath_parse
from jsonpath_ng.exceptions import JsonPathParserError
from jsonschema import Draft202012Validator, SchemaError

from benchpress.assertions.base import parse_json_output
from benchpress.schema import AssertionResult, AssertionSpec, ProviderResponse

_FLAG_MAP: dict[str, re.RegexFlag] = {
    "i": re.IGNORECASE,
    "ignorecase": re.IGNORECASE,
    "m": re.MULTILINE,
    "multiline": re.MULTILINE,
    "s": re.DOTALL,
    "dotall": re.DOTALL,
}


def _resolve_regex_flags(flag_names: list[str]) -> tuple[re.RegexFlag, str | None]:
    combined = re.RegexFlag(0)
    for name in flag_names:
        flag = _FLAG_MAP.get(name.lower())
        if flag is None:
            return combined, f"Unsupported regex flag: '{name}'"
        combined |= flag
    return combined, None


def eval_json_schema(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Validate response JSON strictly against an inline or file-backed JSON Schema."""
    if spec.schema_file is not None:
        schema_path = (suite_dir / spec.schema_file).resolve()
        if not schema_path.is_file():
            return AssertionResult(
                assertion_type="json_schema",
                passed=False,
                target=spec.schema_file,
                message=f"Schema file not found: {schema_path}",
            )
        try:
            schema_obj = json.loads(schema_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return AssertionResult(
                assertion_type="json_schema",
                passed=False,
                target=spec.schema_file,
                message=f"Invalid JSON schema file '{spec.schema_file}': {exc.msg}",
            )
    else:
        schema_obj = spec.json_schema_obj or {}

    try:
        Draft202012Validator.check_schema(schema_obj)
    except SchemaError as exc:
        return AssertionResult(
            assertion_type="json_schema",
            passed=False,
            target=spec.schema_file,
            message=f"Invalid JSON Schema definition: {exc.message}",
        )

    data, err = parse_json_output(
        response.text, strip_markdown_fences=spec.strip_markdown_fences
    )
    if err is not None:
        return AssertionResult(
            assertion_type="json_schema",
            passed=False,
            target=spec.schema_file,
            message=err,
            actual=response.text[:120],
        )

    validator = Draft202012Validator(schema_obj)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    if not errors:
        return AssertionResult(
            assertion_type="json_schema",
            passed=True,
            target=spec.schema_file,
            message="Output matches JSON schema.",
        )

    first = errors[0]
    err_path = "$" + "".join(
        f"[{part}]" if isinstance(part, int) else f".{part}" for part in first.absolute_path
    )
    return AssertionResult(
        assertion_type="json_schema",
        passed=False,
        target=spec.schema_file or err_path,
        message=f"Schema violation at {err_path}: {first.message}",
    )


def eval_json_path(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Evaluate a JSONPath expression and apply configured comparators."""
    del suite_dir
    path_expr = spec.path or ""
    data, err = parse_json_output(
        response.text, strip_markdown_fences=spec.strip_markdown_fences
    )
    if err is not None:
        return AssertionResult(
            assertion_type="json_path",
            passed=False,
            target=path_expr,
            message=err,
            actual=response.text[:120],
        )

    try:
        expr = jsonpath_parse(path_expr)
    except JsonPathParserError as exc:
        return AssertionResult(
            assertion_type="json_path",
            passed=False,
            target=path_expr,
            message=f"Invalid JSONPath '{path_expr}': {exc}",
        )

    matches = [m.value for m in expr.find(data)]
    exists = len(matches) > 0

    if "exists" in spec.model_fields_set and spec.exists is not None:
        if exists != spec.exists:
            return AssertionResult(
                assertion_type="json_path",
                passed=False,
                target=path_expr,
                message=f"Path existence check failed for `{path_expr}`",
                expected=f"exists={spec.exists}",
                actual=f"exists={exists}",
            )
        if not spec.exists:
            return AssertionResult(
                assertion_type="json_path",
                passed=True,
                target=path_expr,
                message=f"Path `{path_expr}` absent as expected.",
            )

    if not exists:
        return AssertionResult(
            assertion_type="json_path",
            passed=False,
            target=path_expr,
            message=f"Path `{path_expr}` did not match any value.",
            expected=spec.equals if "equals" in spec.model_fields_set else "match",
            actual="<missing>",
        )

    actual: Any = matches[0] if len(matches) == 1 else matches

    if "equals" in spec.model_fields_set and actual != spec.equals:
        return AssertionResult(
            assertion_type="json_path",
            passed=False,
            target=path_expr,
            message=f"json_path `{path_expr}` value mismatch",
            expected=spec.equals,
            actual=actual,
        )

    if "contains" in spec.model_fields_set and spec.contains is not None:
        actual_str = actual if isinstance(actual, str) else json.dumps(actual)
        haystack = actual_str if spec.case_sensitive else actual_str.lower()
        needle = spec.contains if spec.case_sensitive else spec.contains.lower()
        if needle not in haystack:
            return AssertionResult(
                assertion_type="json_path",
                passed=False,
                target=path_expr,
                message=f"json_path `{path_expr}` does not contain expected substring",
                expected=f"contains {spec.contains!r}",
                actual=actual,
            )

    if "not_contains" in spec.model_fields_set and spec.not_contains is not None:
        actual_str = actual if isinstance(actual, str) else json.dumps(actual)
        haystack = actual_str if spec.case_sensitive else actual_str.lower()
        needle = spec.not_contains if spec.case_sensitive else spec.not_contains.lower()
        if needle in haystack:
            return AssertionResult(
                assertion_type="json_path",
                passed=False,
                target=path_expr,
                message=f"json_path `{path_expr}` contains forbidden substring",
                expected=f"not_contains {spec.not_contains!r}",
                actual=actual,
            )

    if "regex" in spec.model_fields_set and spec.regex is not None:
        flags, flag_err = _resolve_regex_flags(spec.flags)
        if flag_err is not None:
            return AssertionResult(
                assertion_type="json_path",
                passed=False,
                target=path_expr,
                message=flag_err,
            )
        actual_str = actual if isinstance(actual, str) else json.dumps(actual)
        try:
            matched = re.search(spec.regex, actual_str, flags) is not None
        except re.error as exc:
            return AssertionResult(
                assertion_type="json_path",
                passed=False,
                target=path_expr,
                message=f"Invalid regex '{spec.regex}': {exc}",
            )
        if not matched:
            return AssertionResult(
                assertion_type="json_path",
                passed=False,
                target=path_expr,
                message=f"json_path `{path_expr}` did not match regex",
                expected=f"/{spec.regex}/",
                actual=actual,
            )

    return AssertionResult(
        assertion_type="json_path",
        passed=True,
        target=path_expr,
        message=f"json_path `{path_expr}` passed.",
        actual=actual,
    )


def eval_regex(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Assert that response text matches a regular expression."""
    del suite_dir
    pattern = spec.pattern or ""
    flags, flag_err = _resolve_regex_flags(spec.flags)
    if flag_err is not None:
        return AssertionResult(assertion_type="regex", passed=False, message=flag_err)

    try:
        matched = re.search(pattern, response.text, flags) is not None
    except re.error as exc:
        return AssertionResult(
            assertion_type="regex",
            passed=False,
            message=f"Invalid regex pattern '{pattern}': {exc}",
        )

    if matched:
        return AssertionResult(
            assertion_type="regex",
            passed=True,
            message=f"Output matched /{pattern}/.",
        )
    return AssertionResult(
        assertion_type="regex",
        passed=False,
        message="Output did not match regex pattern",
        expected=f"/{pattern}/",
        actual=response.text[:160],
    )


def eval_contains(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Assert that response text contains a required substring."""
    del suite_dir
    value = spec.value or ""
    haystack = response.text if spec.case_sensitive else response.text.lower()
    needle = value if spec.case_sensitive else value.lower()
    if needle in haystack:
        return AssertionResult(
            assertion_type="contains",
            passed=True,
            message=f"Output contains {value!r}.",
        )
    return AssertionResult(
        assertion_type="contains",
        passed=False,
        message="Output missing expected substring",
        expected=value,
        actual=response.text[:160],
    )


def eval_not_contains(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Assert that response text does not contain a forbidden substring."""
    del suite_dir
    value = spec.value or ""
    haystack = response.text if spec.case_sensitive else response.text.lower()
    needle = value if spec.case_sensitive else value.lower()
    if needle not in haystack:
        return AssertionResult(
            assertion_type="not_contains",
            passed=True,
            message=f"Output does not contain {value!r}.",
        )
    return AssertionResult(
        assertion_type="not_contains",
        passed=False,
        message="Output contained forbidden substring",
        expected=f"not {value!r}",
        actual=response.text[:160],
    )


def eval_max_tokens(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Assert that total token usage stays within the configured budget."""
    del suite_dir
    limit = int(spec.limit or 0)
    actual = response.total_tokens
    if actual <= limit:
        return AssertionResult(
            assertion_type="max_tokens",
            passed=True,
            message=f"Total tokens {actual} <= {limit}.",
            expected=f"<= {limit}",
            actual=actual,
        )
    return AssertionResult(
        assertion_type="max_tokens",
        passed=False,
        message="Token budget exceeded",
        expected=f"<= {limit}",
        actual=actual,
    )


def eval_max_latency_ms(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Assert that response latency stays within the configured millisecond budget."""
    del suite_dir
    limit = float(spec.limit or 0.0)
    actual = response.latency_ms
    if actual <= limit:
        return AssertionResult(
            assertion_type="max_latency_ms",
            passed=True,
            message=f"Latency {actual:.0f}ms <= {limit:.0f}ms.",
            expected=f"<= {limit:.0f}ms",
            actual=f"{actual:.0f}ms",
        )
    return AssertionResult(
        assertion_type="max_latency_ms",
        passed=False,
        message="Latency budget exceeded",
        expected=f"<= {limit:.0f}ms",
        actual=f"{actual:.0f}ms",
    )


def eval_max_cost_usd(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Assert that estimated request cost stays within the configured USD budget."""
    del suite_dir
    limit = float(spec.limit or 0.0)
    actual = response.estimated_cost_usd
    if actual is None:
        return AssertionResult(
            assertion_type="max_cost_usd",
            passed=False,
            message="Estimated cost unavailable for this model; cannot verify max_cost_usd.",
            expected=f"<= ${limit:.6f}",
            actual="unknown",
        )
    if actual <= limit:
        return AssertionResult(
            assertion_type="max_cost_usd",
            passed=True,
            message=f"Estimated cost ${actual:.6f} <= ${limit:.6f}.",
            expected=f"<= ${limit:.6f}",
            actual=f"${actual:.6f}",
        )
    return AssertionResult(
        assertion_type="max_cost_usd",
        passed=False,
        message="Cost budget exceeded",
        expected=f"<= ${limit:.6f}",
        actual=f"${actual:.6f}",
    )
