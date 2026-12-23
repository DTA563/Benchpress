"""Rich terminal reporter matching the Benchpress CLI output design."""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

from benchpress import __version__
from benchpress.schema import AssertionResult, CaseBaselineDelta, SuiteResult


def _supports_utf8(console: Console) -> bool:
    encoding = (console.encoding or "").lower().replace("-", "")
    return encoding.startswith("utf8") or encoding == "utf"


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(value)
    if value is None or isinstance(value, bool | int | float | dict | list):
        return json.dumps(value)
    return str(value)


def _format_baseline_tag(delta: CaseBaselineDelta) -> str:
    tags: list[str] = []
    if delta.regression:
        tags.append("[REGRESSION]")
    if delta.token_delta is not None and delta.token_delta != 0:
        sign = "+" if delta.token_delta > 0 else ""
        tags.append(f"[{sign}{delta.token_delta} tok vs baseline]")
    if not tags:
        return ""
    return "  " + " ".join(tags)


def _render_diff_lines(console: Console, diff_text: str) -> None:
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            style = "dim"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        else:
            style = "dim"
        console.print(f"         {line}", style=style, markup=False)


def _render_assertion_failure(
    console: Console, result: AssertionResult, branch: str
) -> None:
    label = result.assertion_type
    if result.target:
        console.print(
            f"         {branch} Assertion failed: {label} `{result.target}`",
            markup=False,
        )
    else:
        console.print(f"         {branch} Assertion failed: {label}", markup=False)

    if result.expected is not None or result.actual is not None:
        if result.expected is not None:
            console.print(
                f"            Expected: {_format_value(result.expected)}", markup=False
            )
        if result.actual is not None:
            console.print(f"            Actual:   {_format_value(result.actual)}", markup=False)
    else:
        console.print(f"            {result.message}", markup=False)


def render_suite_result(
    result: SuiteResult,
    console: Console | None = None,
    *,
    show_diff: bool = False,
) -> None:
    """Print a concise, CI-readable Rich summary for a completed suite run."""
    active_console = console if console is not None else Console()
    utf8 = _supports_utf8(active_console)

    icon = "🏋️ " if utf8 else ""
    pass_badge = "✅ PASS" if utf8 else "[PASS]"
    fail_badge = "❌ FAIL" if utf8 else "[FAIL]"
    rule_char = "─" if utf8 else "-"
    branch = "└─" if utf8 else "|_"
    divider = rule_char * 79

    active_console.print(
        f"{icon}Benchpress v{__version__} | Suite: {result.suite_name} ({result.model})",
        style="bold",
        markup=False,
    )
    active_console.print(divider, style="dim", markup=False)

    max_id_len = max((len(case.case_id) for case in result.cases), default=0)

    for case in result.cases:
        padded_id = case.case_id.ljust(max_id_len)
        metrics = ""
        if case.response is not None:
            metrics = (
                f"  ({case.response.total_tokens} tok, {case.response.latency_ms:.0f}ms)"
            )
            if case.response.cached:
                metrics += " [cached]"
        baseline_tag = ""
        if case.baseline_delta is not None:
            baseline_tag = _format_baseline_tag(case.baseline_delta)

        if case.passed:
            active_console.print(
                f"{pass_badge}  {padded_id}{metrics}{baseline_tag}",
                style="green",
                markup=False,
            )
        else:
            active_console.print(
                f"{fail_badge}  {padded_id}{metrics}{baseline_tag}",
                style="red",
                markup=False,
            )
            if case.error:
                active_console.print(f"         {branch} Error: {case.error}", markup=False)
            for assertion in case.assertions:
                if not assertion.passed:
                    _render_assertion_failure(active_console, assertion, branch)

        if (
            show_diff
            and case.baseline_delta is not None
            and case.baseline_delta.diff_text
        ):
            _render_diff_lines(active_console, case.baseline_delta.diff_text)

    active_console.print(divider, style="dim", markup=False)

    cost_part = ""
    if result.total_cost_usd is not None:
        cost_part = f" (${result.total_cost_usd:.4f})"

    total_cases = len(result.cases)
    active_console.print(
        f"Summary: {result.passed_count} passed, {result.failed_count} failed | "
        f"Total Tokens: {result.total_tokens}{cost_part} | "
        f"Cache: {result.cache_hits}/{total_cases} hits",
        style="bold",
        markup=False,
    )


def render_matrix_comparison(
    results: list[SuiteResult],
    console: Console | None = None,
) -> None:
    """Render a side-by-side Rich comparison table for a multi-model matrix run."""
    if not results:
        return

    active_console = console if console is not None else Console()
    suite_name = results[0].suite_name

    table = Table(title=f"Matrix Comparison: {suite_name}", header_style="bold")
    table.add_column("Model")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Total Tokens", justify="right")
    table.add_column("Est. Cost", justify="right")
    table.add_column("Cache Hits", justify="right")

    for result in results:
        total_cases = len(result.cases)
        pass_pct = result.pass_rate * 100.0
        pass_style = "green" if result.all_passed else "red"
        cost_str = f"${result.total_cost_usd:.4f}" if result.total_cost_usd is not None else "-"
        table.add_row(
            Text(f"{result.provider}/{result.model}"),
            Text(f"{result.passed_count}/{total_cases} ({pass_pct:.0f}%)", style=pass_style),
            Text(f"{result.avg_latency_ms:.0f}ms"),
            Text(str(result.total_tokens)),
            Text(cost_str),
            Text(f"{result.cache_hits}/{total_cases}"),
        )

    active_console.print()
    active_console.print(table)
