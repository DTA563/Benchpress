"""GitHub Actions Job Summary Markdown reporter."""

from __future__ import annotations

from pathlib import Path

from benchpress.schema import CaseResult, SuiteResult


def _escape_cell(text: str) -> str:
    """Escape pipe characters and newlines so text stays safe inside a GFM table cell."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("|", r"\|").replace("\n", "<br>")


def _format_baseline(case: CaseResult) -> str:
    delta = case.baseline_delta
    if delta is None:
        return "-"

    parts: list[str] = []
    if delta.regression:
        parts.append("REGRESSION")
    if delta.token_delta is not None:
        sign = "+" if delta.token_delta > 0 else ""
        parts.append(f"{sign}{delta.token_delta} tok")
    if delta.output_changed:
        parts.append("output changed")

    if not parts:
        return "unchanged"
    return _escape_cell(", ".join(parts))


def _format_details(case: CaseResult) -> str:
    if case.passed:
        return "-"

    parts: list[str] = []
    if case.error:
        parts.append(f"Error: {case.error}")
    for assertion in case.assertions:
        if assertion.passed:
            continue
        label = assertion.assertion_type
        if assertion.target:
            label = f"{label} `{assertion.target}`"
        if assertion.expected is not None or assertion.actual is not None:
            detail = f"{label}: {assertion.message}"
            if assertion.expected is not None:
                detail += f" (expected {assertion.expected!r}"
                if assertion.actual is not None:
                    detail += f", actual {assertion.actual!r})"
                else:
                    detail += ")"
            else:
                detail += f" (actual {assertion.actual!r})"
            parts.append(detail)
        else:
            parts.append(f"{label}: {assertion.message}")

    if not parts:
        return "Failed"
    return _escape_cell("; ".join(parts))


def render_github_summary(results: list[SuiteResult]) -> str:
    """Render suite results as GitHub-Flavored Markdown for GITHUB_STEP_SUMMARY."""
    total_passed = sum(suite.passed_count for suite in results)
    total_failed = sum(suite.failed_count for suite in results)
    total_cases = sum(len(suite.cases) for suite in results)
    total_tokens = sum(suite.total_tokens for suite in results)
    total_cache_hits = sum(suite.cache_hits for suite in results)

    suite_costs = [
        suite.total_cost_usd for suite in results if suite.total_cost_usd is not None
    ]
    cost_part = f" (${sum(suite_costs):.4f})" if suite_costs else ""

    lines: list[str] = [
        "## Benchpress Summary",
        "",
        (
            f"**Totals:** {total_passed} passed, {total_failed} failed "
            f"({total_cases} cases) | "
            f"**Tokens:** {total_tokens}{cost_part} | "
            f"**Cache:** {total_cache_hits}/{total_cases} hits"
        ),
    ]

    if not results:
        lines.extend(["", "No suite results."])
        return "\n".join(lines) + "\n"

    for suite in results:
        suite_title = _escape_cell(suite.suite_name)
        lines.extend(
            [
                "",
                f"### {suite_title} (`{suite.provider}` / `{suite.model}`)",
                "",
                "| Case | Status | Tokens | Latency | Baseline | Details |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )

        for case in suite.cases:
            case_id = _escape_cell(case.case_id)
            status = "PASS" if case.passed else "FAIL"
            if case.response is not None:
                tokens = f"{case.response.total_tokens}"
                if case.response.cached:
                    tokens += " (cached)"
                latency = f"{case.response.latency_ms:.0f}ms"
            else:
                tokens = "-"
                latency = "-"
            baseline = _format_baseline(case)
            details = _format_details(case)
            lines.append(
                f"| {case_id} | {status} | {tokens} | {latency} | {baseline} | {details} |"
            )

    return "\n".join(lines) + "\n"


def write_github_summary(
    results: list[SuiteResult], output_path: Path, *, append: bool = False
) -> Path:
    """Write or append the rendered GitHub Actions summary Markdown to output_path."""
    markdown = render_github_summary(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if append and output_path.exists():
        existing = output_path.read_text(encoding="utf-8")
        if existing and not existing.endswith("\n\n"):
            separator = "\n" if existing.endswith("\n") else "\n\n"
            markdown = separator + markdown
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(markdown)
    else:
        output_path.write_text(markdown, encoding="utf-8")

    return output_path
