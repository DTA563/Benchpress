"""Tests for deterministic baseline saving, loading, and regression diffing."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from benchpress.baseline import (
    BaselineCaseEntry,
    BaselineFile,
    apply_baseline_diff,
    baseline_path_for,
    load_baseline,
    save_baseline,
    suite_slug,
)
from benchpress.schema import CaseResult, ProviderResponse, SuiteResult, ToolCall


def _make_case(
    case_id: str,
    *,
    passed: bool = True,
    text: str = "ok",
    total_tokens: int = 100,
    latency_ms: float = 250.0,
    tool_calls: list[ToolCall] | None = None,
    with_response: bool = True,
) -> CaseResult:
    response = (
        ProviderResponse(
            text=text,
            tool_calls=tool_calls or [],
            prompt_tokens=total_tokens // 2,
            completion_tokens=total_tokens - (total_tokens // 2),
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )
        if with_response
        else None
    )
    return CaseResult(
        case_id=case_id,
        passed=passed,
        response=response,
        error=None if with_response else "boom",
    )


def _make_suite(
    cases: list[CaseResult],
    *,
    source_path: Path = Path("suites/Customer Support.suite.yaml"),
    suite_name: str = "Customer Support",
    provider: str = "openai",
    model: str = "gpt-4o-mini",
) -> SuiteResult:
    return SuiteResult(
        suite_name=suite_name,
        provider=provider,
        model=model,
        source_path=source_path,
        cases=cases,
    )


def test_suite_slug_sanitization_and_fallback() -> None:
    slug = suite_slug(Path("suites/My Suite v1.2!.yaml"), "Ignored Name")
    assert slug == "my-suite-v1-2"
    assert re.fullmatch(r"[a-z0-9_-]+", slug)

    assert suite_slug(Path("suites/valid_slug-01.yaml"), "Other") == "valid_slug-01"
    assert suite_slug(Path("!!!.yaml"), "Billing Triage #2") == "billing-triage-2"
    assert suite_slug(Path(""), "Fallback_Suite") == "fallback_suite"
    assert suite_slug(Path("$$$.yaml"), "@@@") == "suite"


def test_baseline_path_for(tmp_path: Path) -> None:
    result = _make_suite([_make_case("c1")], source_path=Path("evals/Auth Flow.yaml"))
    expected = tmp_path / "baselines" / "auth-flow.json"
    assert baseline_path_for(tmp_path, result) == expected


def test_save_baseline_writes_deterministic_sorted_json(tmp_path: Path) -> None:
    tc = ToolCall(id="call_1", name="lookup", arguments={"z": 1, "a": 2})
    suite_ab = _make_suite(
        [
            _make_case("b_case", text="beta", total_tokens=40, latency_ms=10.5),
            _make_case("a_case", text="alpha", total_tokens=20, latency_ms=5.0, tool_calls=[tc]),
        ]
    )
    suite_ba = _make_suite(list(reversed(suite_ab.cases)))

    path1 = save_baseline(tmp_path / "run1", suite_ab)
    path2 = save_baseline(tmp_path / "run2", suite_ba)

    raw1 = path1.read_bytes()
    raw2 = path2.read_bytes()
    assert raw1 == raw2
    assert b"\r\n" not in raw1
    assert raw1.endswith(b"\n")

    text = raw1.decode("utf-8")
    parsed = json.loads(text)
    assert text == json.dumps(parsed, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert list(parsed["cases"].keys()) == ["a_case", "b_case"]
    assert list(parsed["cases"]["a_case"]["tool_calls"][0]["arguments"].keys()) == ["a", "z"]


def test_save_and_load_baseline_roundtrip(tmp_path: Path) -> None:
    tc = ToolCall(id="t1", name="get_order", arguments={"order_id": "9921"})
    result = _make_suite(
        [
            _make_case(
                "order_lookup",
                passed=True,
                text="Order #9921 is shipped.",
                total_tokens=42,
                latency_ms=123.5,
                tool_calls=[tc],
            ),
            _make_case("errored_case", passed=False, with_response=False),
        ]
    )

    state_dir = tmp_path / ".benchpress"
    path = save_baseline(state_dir, result)
    assert path.exists()

    loaded = load_baseline(state_dir, result)
    assert loaded is not None
    assert loaded.version == 1
    assert loaded.suite_name == result.suite_name
    assert loaded.provider == result.provider
    assert loaded.model == result.model
    assert set(loaded.cases.keys()) == {"order_lookup", "errored_case"}

    entry = loaded.cases["order_lookup"]
    expected_sha = hashlib.sha256(b"Order #9921 is shipped.").hexdigest()
    assert entry.passed is True
    assert entry.output_sha256 == expected_sha
    assert entry.output_text == "Order #9921 is shipped."
    assert entry.tool_calls == [
        {"id": "t1", "name": "get_order", "arguments": {"order_id": "9921"}}
    ]
    assert entry.total_tokens == 42
    assert entry.latency_ms == 123.5

    err_entry = loaded.cases["errored_case"]
    assert err_entry.passed is False
    assert err_entry.output_text == ""
    assert err_entry.tool_calls == []
    assert err_entry.total_tokens == 0
    assert err_entry.latency_ms == 0.0


def test_load_baseline_returns_none_when_missing(tmp_path: Path) -> None:
    result = _make_suite([_make_case("c1")])
    assert load_baseline(tmp_path, result) is None


def test_apply_baseline_diff_deltas_drift_regression_and_unmatched() -> None:
    base_suite = _make_suite(
        [
            _make_case(
                "unchanged",
                passed=True,
                text="Line 1\nLine 2",
                total_tokens=100,
                latency_ms=200.0,
            ),
            _make_case(
                "drifted",
                passed=True,
                text="hello\nworld",
                total_tokens=100,
                latency_ms=300.0,
            ),
            _make_case(
                "regressed",
                passed=True,
                text="pass output",
                total_tokens=50,
                latency_ms=100.0,
            ),
            _make_case(
                "still_failing",
                passed=False,
                text="fail output",
                total_tokens=50,
                latency_ms=100.0,
            ),
            _make_case(
                "tool_drift",
                passed=True,
                text="same text",
                tool_calls=[ToolCall(id="1", name="search", arguments={"q": "old"})],
            ),
        ]
    )
    baseline = BaselineFile(
        suite_name=base_suite.suite_name,
        provider=base_suite.provider,
        model=base_suite.model,
        cases={
            case.case_id: BaselineCaseEntry(
                case_id=case.case_id,
                passed=case.passed,
                output_sha256=hashlib.sha256(
                    (case.response.text if case.response else "").encode("utf-8")
                ).hexdigest(),
                output_text=case.response.text if case.response else "",
                tool_calls=[
                    tc.model_dump(mode="json")
                    for tc in (case.response.tool_calls if case.response else [])
                ],
                total_tokens=case.response.total_tokens if case.response else 0,
                latency_ms=case.response.latency_ms if case.response else 0.0,
            )
            for case in base_suite.cases
        },
    )

    current_suite = _make_suite(
        [
            _make_case(
                "unchanged",
                passed=True,
                text="Line 1\nLine 2",
                total_tokens=85,
                latency_ms=175.5,
            ),
            _make_case(
                "drifted",
                passed=True,
                text="hello\nbenchpress",
                total_tokens=130,
                latency_ms=340.25,
            ),
            _make_case(
                "regressed",
                passed=False,
                text="bad output",
                total_tokens=60,
                latency_ms=120.0,
            ),
            _make_case(
                "still_failing",
                passed=False,
                text="fail output",
                total_tokens=50,
                latency_ms=100.0,
            ),
            _make_case(
                "tool_drift",
                passed=True,
                text="same text",
                tool_calls=[ToolCall(id="1", name="search", arguments={"q": "new"})],
            ),
            _make_case("new_case", passed=True, text="brand new"),
        ]
    )

    diffed = apply_baseline_diff(current_suite, baseline)

    # Does not mutate input suite or case objects
    assert diffed is not current_suite
    assert all(c.baseline_delta is None for c in current_suite.cases)

    by_id = {c.case_id: c for c in diffed.cases}

    unchanged = by_id["unchanged"].baseline_delta
    assert unchanged is not None
    assert unchanged.token_delta == -15
    assert unchanged.latency_delta_ms == -24.5
    assert unchanged.output_changed is False
    assert unchanged.regression is False
    assert unchanged.diff_text is None

    drifted = by_id["drifted"].baseline_delta
    assert drifted is not None
    assert drifted.token_delta == 30
    assert drifted.latency_delta_ms == 40.25
    assert drifted.output_changed is True
    assert drifted.regression is False
    assert drifted.diff_text is not None
    assert "--- baseline/drifted" in drifted.diff_text
    assert "+++ current/drifted" in drifted.diff_text
    assert "-world" in drifted.diff_text
    assert "+benchpress" in drifted.diff_text

    regressed = by_id["regressed"].baseline_delta
    assert regressed is not None
    assert regressed.regression is True
    assert regressed.output_changed is True
    assert regressed.token_delta == 10
    assert regressed.latency_delta_ms == 20.0
    assert regressed.diff_text is not None

    still_failing = by_id["still_failing"].baseline_delta
    assert still_failing is not None
    assert still_failing.regression is False
    assert still_failing.output_changed is False
    assert still_failing.diff_text is None

    tool_drift = by_id["tool_drift"].baseline_delta
    assert tool_drift is not None
    assert tool_drift.output_changed is True
    assert tool_drift.diff_text is not None
    assert '-      "q": "old"' in tool_drift.diff_text
    assert '+      "q": "new"' in tool_drift.diff_text

    assert by_id["new_case"].baseline_delta is None


def test_apply_baseline_diff_handles_missing_response_regression() -> None:
    baseline = BaselineFile(
        suite_name="Test",
        provider="openai",
        model="gpt-4o-mini",
        cases={
            "c1": BaselineCaseEntry(
                case_id="c1",
                passed=True,
                output_sha256=hashlib.sha256(b"ok").hexdigest(),
                output_text="ok",
                tool_calls=[],
                total_tokens=10,
                latency_ms=50.0,
            )
        },
    )
    current = _make_suite([_make_case("c1", passed=False, with_response=False)])
    diffed = apply_baseline_diff(current, baseline)
    delta = diffed.cases[0].baseline_delta
    assert delta is not None
    assert delta.regression is True
    assert delta.token_delta is None
    assert delta.latency_delta_ms is None
    assert delta.output_changed is False
    assert delta.diff_text is None


def test_apply_baseline_diff_handles_trailing_newline_only_change() -> None:
    baseline = BaselineFile(
        suite_name="Test",
        provider="openai",
        model="gpt-4o-mini",
        cases={
            "c1": BaselineCaseEntry(
                case_id="c1",
                passed=True,
                output_sha256=hashlib.sha256(b"hello").hexdigest(),
                output_text="hello",
                tool_calls=[],
                total_tokens=10,
                latency_ms=50.0,
            )
        },
    )
    current = _make_suite([_make_case("c1", passed=True, text="hello\n")])
    diffed = apply_baseline_diff(current, baseline)
    delta = diffed.cases[0].baseline_delta
    assert delta is not None
    assert delta.output_changed is True
    assert delta.diff_text is not None
    assert "-'hello'" in delta.diff_text
    assert "+'hello\\n'" in delta.diff_text
