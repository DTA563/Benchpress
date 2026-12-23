"""Unit tests for eval_tool_called and the GitHub Actions summary reporter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from benchpress.assertions.tool_called import eval_tool_called
from benchpress.reporters.github import render_github_summary, write_github_summary
from benchpress.schema import (
    AssertionResult,
    CaseBaselineDelta,
    CaseResult,
    ProviderResponse,
    SuiteResult,
    ToolCall,
)


@dataclass
class _ToolCalledSpec:
    name: str | None
    called: bool = True
    arguments: dict[str, Any] | None = None
    arguments_subset: dict[str, Any] | None = None
    min_calls: int | None = None
    max_calls: int | None = None


def _response_with_tools(*calls: tuple[str, dict[str, Any]]) -> ProviderResponse:
    return ProviderResponse(
        tool_calls=[
            ToolCall(id=f"call_{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(calls)
        ]
    )


class TestEvalToolCalled:
    def test_missing_or_empty_name_fails(self, tmp_path: Path) -> None:
        resp = _response_with_tools(("search", {"q": "hi"}))
        for bad_name in (None, ""):
            res = eval_tool_called(_ToolCalledSpec(name=bad_name), resp, tmp_path)
            assert not res.passed
            assert res.assertion_type == "tool_called"

    def test_called_true_passes_with_dataclass_and_namespace(self, tmp_path: Path) -> None:
        resp = _response_with_tools(("get_weather", {"city": "NYC"}))
        res_dc = eval_tool_called(_ToolCalledSpec(name="get_weather"), resp, tmp_path)
        res_ns = eval_tool_called(SimpleNamespace(name="get_weather"), resp, tmp_path)
        assert res_dc.passed
        assert res_dc.target == "get_weather"
        assert res_ns.passed

    def test_called_true_fails_when_not_called(self, tmp_path: Path) -> None:
        resp = _response_with_tools(("other_tool", {}))
        res = eval_tool_called(_ToolCalledSpec(name="get_weather"), resp, tmp_path)
        assert not res.passed
        assert res.target == "get_weather"
        assert res.expected == "called"
        assert res.actual == ["other_tool"]

    def test_called_true_fails_when_no_tools_called(self, tmp_path: Path) -> None:
        res = eval_tool_called(_ToolCalledSpec(name="get_weather"), ProviderResponse(), tmp_path)
        assert not res.passed
        assert res.target == "get_weather"
        assert res.actual == "0 calls"

    def test_called_none_defaults_to_true(self, tmp_path: Path) -> None:
        spec = SimpleNamespace(name="search", called=None)
        res = eval_tool_called(spec, ProviderResponse(), tmp_path)
        assert not res.passed
        assert res.target == "search"

    def test_called_false_passes_when_absent(self, tmp_path: Path) -> None:
        resp = _response_with_tools(("other_tool", {"x": 1}))
        res = eval_tool_called(
            _ToolCalledSpec(name="delete_db", called=False), resp, tmp_path
        )
        assert res.passed
        assert res.target == "delete_db"

    def test_called_false_fails_when_present(self, tmp_path: Path) -> None:
        resp = _response_with_tools(("delete_db", {"id": 1}), ("delete_db", {"id": 2}))
        res = eval_tool_called(
            _ToolCalledSpec(name="delete_db", called=False), resp, tmp_path
        )
        assert not res.passed
        assert res.target == "delete_db"
        assert res.expected == "not called"
        assert res.actual == "2 call(s)"

    def test_min_calls_and_max_calls(self, tmp_path: Path) -> None:
        resp = _response_with_tools(("fetch", {"p": 1}), ("fetch", {"p": 2}))

        ok = eval_tool_called(
            _ToolCalledSpec(name="fetch", min_calls=2, max_calls=3), resp, tmp_path
        )
        assert ok.passed

        too_few = eval_tool_called(
            _ToolCalledSpec(name="fetch", min_calls=3), resp, tmp_path
        )
        assert not too_few.passed
        assert too_few.target == "fetch"
        assert too_few.expected == ">= 3 call(s)"
        assert too_few.actual == "2 call(s)"

        too_many = eval_tool_called(
            _ToolCalledSpec(name="fetch", max_calls=1), resp, tmp_path
        )
        assert not too_many.passed
        assert too_many.target == "fetch"
        assert too_many.expected == "<= 1 call(s)"
        assert too_many.actual == "2 call(s)"

    def test_min_calls_zero_with_called_true_still_requires_call(self, tmp_path: Path) -> None:
        res = eval_tool_called(
            _ToolCalledSpec(name="fetch", called=True, min_calls=0),
            ProviderResponse(),
            tmp_path,
        )
        assert not res.passed
        assert res.target == "fetch"

    def test_exact_arguments_match_and_mismatch(self, tmp_path: Path) -> None:
        resp = _response_with_tools(
            ("lookup", {"id": 1, "active": True}),
            ("lookup", {"id": 2, "active": False}),
        )

        hit = eval_tool_called(
            _ToolCalledSpec(name="lookup", arguments={"id": 2, "active": False}),
            resp,
            tmp_path,
        )
        assert hit.passed

        extra_key = eval_tool_called(
            _ToolCalledSpec(name="lookup", arguments={"id": 1}), resp, tmp_path
        )
        assert not extra_key.passed
        assert extra_key.target == "lookup"
        assert extra_key.expected == {"id": 1}
        assert isinstance(extra_key.actual, list)

        bool_vs_int = eval_tool_called(
            _ToolCalledSpec(name="lookup", arguments={"id": True, "active": 1}),
            resp,
            tmp_path,
        )
        assert not bool_vs_int.passed

    def test_arguments_subset_deep_dicts_and_lists(self, tmp_path: Path) -> None:
        resp = _response_with_tools(
            (
                "query",
                {
                    "filters": {"status": "open", "priority": "high", "owner": "alice"},
                    "tags": ["billing", "urgent", "vip"],
                    "items": [
                        {"sku": "A1", "qty": 2, "warehouse": "east"},
                        {"sku": "B2", "qty": 1, "warehouse": "west"},
                    ],
                    "meta": {"retry": False},
                },
            )
        )

        # Empty subset matches any call
        assert eval_tool_called(
            _ToolCalledSpec(name="query", arguments_subset={}), resp, tmp_path
        ).passed

        # Nested dict + list subset match
        ok = eval_tool_called(
            _ToolCalledSpec(
                name="query",
                arguments_subset={
                    "filters": {"status": "open"},
                    "tags": ["urgent"],
                    "items": [{"sku": "B2"}],
                },
            ),
            resp,
            tmp_path,
        )
        assert ok.passed

        # Missing nested key fails
        missing_key = eval_tool_called(
            _ToolCalledSpec(
                name="query", arguments_subset={"filters": {"region": "us"}}
            ),
            resp,
            tmp_path,
        )
        assert not missing_key.passed
        assert missing_key.target == "query"
        assert missing_key.expected == {"filters": {"region": "us"}}
        assert isinstance(missing_key.actual, dict)

        # Duplicate item in expected list must match distinct actual elements
        dup_list = eval_tool_called(
            _ToolCalledSpec(
                name="query", arguments_subset={"tags": ["urgent", "urgent"]}
            ),
            resp,
            tmp_path,
        )
        assert not dup_list.passed

        # Type mismatch (dict vs scalar) fails
        type_mismatch = eval_tool_called(
            _ToolCalledSpec(name="query", arguments_subset={"filters": "open"}),
            resp,
            tmp_path,
        )
        assert not type_mismatch.passed

        # Bool vs int mismatch fails
        bool_int = eval_tool_called(
            _ToolCalledSpec(name="query", arguments_subset={"meta": {"retry": 0}}),
            resp,
            tmp_path,
        )
        assert not bool_int.passed

    def test_exact_arguments_and_subset_together(self, tmp_path: Path) -> None:
        resp = _response_with_tools(("op", {"a": 1, "b": 2}))

        ok = eval_tool_called(
            _ToolCalledSpec(name="op", arguments={"a": 1, "b": 2}, arguments_subset={"a": 1}),
            resp,
            tmp_path,
        )
        assert ok.passed

        conflict = eval_tool_called(
            _ToolCalledSpec(name="op", arguments={"a": 1, "b": 2}, arguments_subset={"a": 9}),
            resp,
            tmp_path,
        )
        assert not conflict.passed
        assert conflict.expected == {"a": 9}


class TestGitHubReporter:
    def test_render_empty_results(self) -> None:
        md = render_github_summary([])
        assert md.startswith("## Benchpress Summary\n")
        assert "0 passed, 0 failed" in md
        assert "No suite results." in md

    def test_render_single_and_multiple_suites_with_escaping_and_baselines(self) -> None:
        suite1 = SuiteResult(
            suite_name="Support | Triage",
            provider="anthropic",
            model="claude-sonnet-4",
            source_path=Path("suites/support.yaml"),
            cases=[
                CaseResult(
                    case_id="case_pass",
                    passed=True,
                    response=ProviderResponse(
                        total_tokens=120,
                        latency_ms=450.4,
                        estimated_cost_usd=0.0025,
                        cached=True,
                    ),
                    baseline_delta=CaseBaselineDelta(token_delta=-10),
                ),
                CaseResult(
                    case_id="case | fail\nline2",
                    passed=False,
                    response=ProviderResponse(
                        total_tokens=200,
                        latency_ms=910.0,
                        estimated_cost_usd=0.0050,
                    ),
                    assertions=[
                        AssertionResult(
                            assertion_type="tool_called",
                            passed=False,
                            target="lookup|user",
                            message="bad\nargs",
                            expected={"id": 1},
                            actual={"id": 2},
                        )
                    ],
                    baseline_delta=CaseBaselineDelta(
                        token_delta=45, output_changed=True, regression=True
                    ),
                ),
            ],
        )
        suite2 = SuiteResult(
            suite_name="Docs",
            provider="gemini",
            model="gemini-2.5-flash",
            source_path=Path("suites/docs.yaml"),
            cases=[
                CaseResult(
                    case_id="error_case",
                    passed=False,
                    error="Timeout | retry\nexhausted",
                ),
                CaseResult(
                    case_id="unchanged_case",
                    passed=True,
                    response=ProviderResponse(total_tokens=50, latency_ms=100.0),
                    baseline_delta=CaseBaselineDelta(),
                ),
            ],
        )

        md = render_github_summary([suite1, suite2])

        assert "## Benchpress Summary" in md
        assert "**Totals:** 2 passed, 2 failed (4 cases)" in md
        assert "**Tokens:** 370 ($0.0075)" in md
        assert "**Cache:** 1/4 hits" in md
        assert "| Case | Status | Tokens | Latency | Baseline | Details |" in md
        assert "### Support \\| Triage (`anthropic` / `claude-sonnet-4`)" in md
        assert "120 (cached)" in md
        assert "450ms" in md
        assert "-10 tok" in md
        assert "REGRESSION, +45 tok, output changed" in md
        assert "case \\| fail<br>line2" in md
        assert "lookup\\|user" in md
        assert "bad<br>args" in md
        assert "Error: Timeout \\| retry<br>exhausted" in md
        assert "| unchanged_case | PASS | 50 | 100ms | unchanged | - |" in md
        assert md.endswith("\n")

    def test_write_github_summary_create_overwrite_and_append(self, tmp_path: Path) -> None:
        suite = SuiteResult(
            suite_name="Basic",
            provider="openai",
            model="gpt-4o-mini",
            source_path=Path("suites/basic.yaml"),
            cases=[
                CaseResult(
                    case_id="c1",
                    passed=True,
                    response=ProviderResponse(total_tokens=40, latency_ms=80.0),
                )
            ],
        )
        out = tmp_path / "nested" / "dir" / "summary.md"

        # Create missing parent dirs
        returned = write_github_summary([suite], out)
        assert returned == out
        first_content = out.read_text(encoding="utf-8")
        assert first_content == render_github_summary([suite])

        # Overwrite when append=False
        out.write_text("stale content", encoding="utf-8")
        write_github_summary([suite], out, append=False)
        assert "stale content" not in out.read_text(encoding="utf-8")

        # Append to existing file without trailing newline
        out.write_text("Existing line", encoding="utf-8")
        write_github_summary([suite], out, append=True)
        appended = out.read_text(encoding="utf-8")
        assert appended.startswith("Existing line\n\n## Benchpress Summary\n")

        # Append when file does not exist yet
        fresh = tmp_path / "fresh.md"
        write_github_summary([suite], fresh, append=True)
        assert fresh.read_text(encoding="utf-8") == render_github_summary([suite])
