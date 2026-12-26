"""Unit and CLI tests for the --format json machine-readable reporter."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from benchpress import __version__
from benchpress.cli import app
from benchpress.reporters.json_reporter import render_json_report
from benchpress.schema import (
    AssertionResult,
    CaseBaselineDelta,
    CaseResult,
    ProviderResponse,
    SuiteResult,
)

runner = CliRunner()


def test_render_json_report_strips_raw_and_aggregates_summary() -> None:
    suite_a = SuiteResult(
        suite_name="Alpha",
        provider="openai",
        model="gpt-4o-mini",
        source_path=Path("evals/alpha.yaml"),
        cases=[
            CaseResult(
                case_id="c1",
                passed=True,
                response=ProviderResponse(
                    text='{"ok": true}',
                    prompt_tokens=20,
                    completion_tokens=10,
                    total_tokens=30,
                    latency_ms=100.0,
                    estimated_cost_usd=0.0001,
                    cached=True,
                    raw={"secret_debug_blob": "should_be_stripped"},
                ),
                assertions=[
                    AssertionResult(
                        assertion_type="json_path",
                        passed=True,
                        target="$.ok",
                        message="ok",
                    )
                ],
                baseline_delta=CaseBaselineDelta(token_delta=5, output_changed=False),
            )
        ],
    )
    suite_b = SuiteResult(
        suite_name="Beta",
        provider="anthropic",
        model="claude-3-5-haiku-latest",
        source_path=Path("evals/beta.yaml"),
        cases=[
            CaseResult(
                case_id="c2",
                passed=False,
                response=ProviderResponse(
                    text='{"ok": false}',
                    prompt_tokens=40,
                    completion_tokens=10,
                    total_tokens=50,
                    latency_ms=200.0,
                    estimated_cost_usd=0.0002,
                    cached=False,
                    raw={"huge": True},
                ),
                assertions=[
                    AssertionResult(
                        assertion_type="json_path",
                        passed=False,
                        target="$.ok",
                        message="mismatch",
                        expected=True,
                        actual=False,
                    )
                ],
                baseline_delta=CaseBaselineDelta(
                    token_delta=20,
                    output_changed=True,
                    regression=True,
                    diff_text="-true\n+false",
                ),
            )
        ],
    )

    data = json.loads(render_json_report([suite_a, suite_b]))
    assert data["version"] == __version__
    assert data["all_passed"] is False
    assert data["summary"] == {
        "suites": 2,
        "total_cases": 2,
        "passed": 1,
        "failed": 1,
        "total_tokens": 80,
        "total_cost_usd": pytest.approx(0.0003),
        "cache_hits": 1,
    }
    assert "raw" not in data["suites"][0]["cases"][0]["response"]
    assert "raw" not in data["suites"][1]["cases"][0]["response"]
    assert data["suites"][1]["cases"][0]["baseline_delta"]["regression"] is True


def test_cli_format_json_pass_regression_and_invalid_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        """
name: "JSON CLI Suite"
provider: "openai"
model: "gpt-4o-mini"
cases:
  - id: "check_intent"
    input: "Refund order #1"
    assert:
      - type: "json_path"
        path: "$.intent"
        equals: "billing_refund"
""",
        encoding="utf-8",
    )
    state_dir = tmp_path / ".benchpress"

    # Invalid format exits 2
    res_bad = runner.invoke(app, ["run", str(suite_file), "--format", "xml"])
    assert res_bad.exit_code == 2

    # First run: pass + save baseline + pure JSON stdout
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"intent": "billing_refund"}'}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )
        )
        res_pass = runner.invoke(
            app,
            [
                "run",
                str(suite_file),
                "--no-cache",
                "--state-dir",
                str(state_dir),
                "--update-baseline",
                "--format",
                "json",
            ],
        )

    assert res_pass.exit_code == 0
    pass_payload = json.loads(res_pass.output)
    assert pass_payload["all_passed"] is True
    assert pass_payload["summary"]["passed"] == 1
    assert pass_payload["summary"]["total_tokens"] == 30

    # Second run: regression + higher tokens -> exit 1, stdout is STILL valid JSON
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"intent": "general_inquiry"}'}}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
                },
            )
        )
        res_reg = runner.invoke(
            app,
            [
                "run",
                str(suite_file),
                "--no-cache",
                "--state-dir",
                str(state_dir),
                "--diff",
                "-f",
                "json",
            ],
        )

    assert res_reg.exit_code == 1
    reg_payload = json.loads(res_reg.output)
    assert reg_payload["all_passed"] is False
    delta = reg_payload["suites"][0]["cases"][0]["baseline_delta"]
    assert delta["regression"] is True
    assert delta["token_delta"] == 30
    assert delta["output_changed"] is True
