"""End-to-end mocked integration tests for Phase 2 (v0.2) features."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import ValidationError
from typer.testing import CliRunner

from benchpress.cli import app
from benchpress.loader import load_suite
from benchpress.providers import get_provider
from benchpress.providers.anthropic import AnthropicProvider
from benchpress.providers.gemini import GeminiProvider
from benchpress.runner import RunOptions, run_suite
from benchpress.schema import AssertionSpec

runner = CliRunner()


def test_get_provider_routes_anthropic_and_gemini() -> None:
    assert isinstance(get_provider("anthropic"), AnthropicProvider)
    assert isinstance(get_provider("ANTHROPIC"), AnthropicProvider)
    assert isinstance(get_provider("gemini"), GeminiProvider)
    assert isinstance(get_provider(" Gemini "), GeminiProvider)


def test_tool_called_schema_validation() -> None:
    spec = AssertionSpec(
        type="tool_called",
        name="issue_refund",
        arguments_subset={"order_id": "9921"},
        min_calls=1,
        max_calls=2,
    )
    assert spec.called is True
    assert spec.name == "issue_refund"

    with pytest.raises(ValidationError, match="non-empty 'name'"):
        AssertionSpec(type="tool_called")

    with pytest.raises(ValidationError, match="non-empty 'name'"):
        AssertionSpec(type="tool_called", name="   ")

    with pytest.raises(ValidationError, match="min_calls"):
        AssertionSpec(type="tool_called", name="foo", min_calls=-1)

    with pytest.raises(ValidationError, match="max_calls"):
        AssertionSpec(type="tool_called", name="foo", max_calls=-1)

    with pytest.raises(ValidationError, match="min_calls.*max_calls"):
        AssertionSpec(type="tool_called", name="foo", min_calls=3, max_calls=1)


async def test_anthropic_suite_with_tool_called_assertion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    suite_file = tmp_path / "anthropic_tools.yaml"
    suite_file.write_text(
        """
name: "Anthropic Refund Agent"
provider: "anthropic"
model: "claude-3-5-sonnet-20241022"
tools:
  - type: "function"
    function:
      name: "issue_refund"
      description: "Issue a refund for an order"
      parameters:
        type: "object"
        properties:
          order_id:
            type: "string"
        required: ["order_id"]
cases:
  - id: "refund_valid"
    input: "Please refund order #9921."
    assert:
      - type: "tool_called"
        name: "issue_refund"
        arguments_subset:
          order_id: "9921"
        min_calls: 1
        max_calls: 1
      - type: "tool_called"
        name: "delete_account"
        called: false
""",
        encoding="utf-8",
    )

    loaded = load_suite(suite_file)
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "text", "text": "Issuing refund now."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "issue_refund",
                            "input": {"order_id": "9921", "reason": "duplicate"},
                        },
                    ],
                    "usage": {"input_tokens": 80, "output_tokens": 25},
                },
            )
        )
        result = await run_suite(loaded, RunOptions(no_cache=True))

    assert route.called
    assert result.all_passed is True
    assert result.total_tokens == 105
    assert result.cases[0].response is not None
    assert result.cases[0].response.tool_calls[0].name == "issue_refund"


async def test_gemini_suite_with_tool_called_assertion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    suite_file = tmp_path / "gemini_tools.yaml"
    suite_file.write_text(
        """
name: "Gemini Lookup Agent"
provider: "gemini"
model: "gemini-2.0-flash"
tools:
  - type: "function"
    function:
      name: "lookup_order"
      description: "Look up an order"
      parameters:
        type: "object"
        properties:
          order_id:
            type: "string"
cases:
  - id: "lookup_pass"
    input: "Where is order 42?"
    assert:
      - type: "tool_called"
        name: "lookup_order"
        arguments:
          order_id: "42"
  - id: "lookup_fail"
    input: "Where is order 99?"
    assert:
      - type: "tool_called"
        name: "lookup_order"
        arguments:
          order_id: "99"
""",
        encoding="utf-8",
    )

    loaded = load_suite(suite_file)

    def _mock_gemini(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        text = body["contents"][0]["parts"][0]["text"]
        args = {"order_id": "42"} if "42" in text else {"order_id": "WRONG"}
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"functionCall": {"name": "lookup_order", "args": args}}
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 40,
                    "candidatesTokenCount": 15,
                    "totalTokenCount": 55,
                },
            },
        )

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
        ).mock(side_effect=_mock_gemini)
        result = await run_suite(loaded, RunOptions(no_cache=True))

    assert route.call_count == 2
    assert result.passed_count == 1
    assert result.failed_count == 1
    by_id = {c.case_id: c for c in result.cases}
    assert by_id["lookup_pass"].passed is True
    assert by_id["lookup_fail"].passed is False


def test_cli_baseline_update_diff_and_github_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    state_dir = tmp_path / ".benchpress"
    summary_file = tmp_path / "summary.md"
    suite_file = tmp_path / "triage_suite.yaml"
    suite_file.write_text(
        """
name: "Baseline CLI Suite"
provider: "openai"
model: "gpt-4o-mini"
cases:
  - id: "case_a"
    input: "hello"
    assert:
      - type: "contains"
        value: "approved"
""",
        encoding="utf-8",
    )

    # 1. --diff with no existing baseline prints a dim note and succeeds without failing.
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": "status: approved"}}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )
        )
        res_no_base = runner.invoke(
            app,
            [
                "run",
                str(suite_file),
                "--no-cache",
                "--state-dir",
                str(state_dir),
                "--diff",
            ],
        )

    assert res_no_base.exit_code == 0
    assert "No baseline found" in res_no_base.output

    # 2. --update-baseline writes .benchpress/baselines/<slug>.json.
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": "status: approved"}}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )
        )
        res_save = runner.invoke(
            app,
            [
                "run",
                str(suite_file),
                "--no-cache",
                "--state-dir",
                str(state_dir),
                "--update-baseline",
            ],
        )

    assert res_save.exit_code == 0
    baseline_path = state_dir / "baselines" / "triage_suite.json"
    assert baseline_path.exists()
    assert "Saved baseline:" in res_save.output

    # 3. Drift from PASS -> FAIL triggers [REGRESSION], token delta, unified diff, and GFM summary.
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": "status: denied"}}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 22, "total_tokens": 42},
                },
            )
        )
        res_diff = runner.invoke(
            app,
            [
                "run",
                str(suite_file),
                "--no-cache",
                "--state-dir",
                str(state_dir),
                "--diff",
                "--github-summary",
                str(summary_file),
            ],
        )

    assert res_diff.exit_code == 1
    assert "[REGRESSION]" in res_diff.output
    assert "[+12 tok vs baseline]" in res_diff.output
    assert "--- baseline/case_a" in res_diff.output
    assert "+++ current/case_a" in res_diff.output
    assert "-status: approved" in res_diff.output
    assert "+status: denied" in res_diff.output

    summary_md = summary_file.read_text(encoding="utf-8")
    assert "## Benchpress Summary" in summary_md
    assert "| Case | Status | Tokens | Latency | Baseline | Details |" in summary_md
    assert "case_a" in summary_md
    assert "FAIL" in summary_md
    assert "REGRESSION" in summary_md
    assert "+12 tok" in summary_md


def test_cli_github_summary_appends_when_matching_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    env_summary = tmp_path / "gha_step_summary.md"
    env_summary.write_text("# Existing Header\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(env_summary))

    suite_file = tmp_path / "simple.yaml"
    suite_file.write_text(
        """
name: "Append Check"
provider: "openai"
model: "gpt-4o-mini"
cases:
  - id: "ok"
    input: "hi"
    assert:
      - type: "contains"
        value: "hello"
""",
        encoding="utf-8",
    )

    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "hello world"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                },
            )
        )
        res = runner.invoke(
            app,
            [
                "run",
                str(suite_file),
                "--no-cache",
                "--github-summary",
                str(env_summary),
            ],
        )

    assert res.exit_code == 0
    content = env_summary.read_text(encoding="utf-8")
    assert content.startswith("# Existing Header\n")
    assert "## Benchpress Summary" in content
    assert "| ok | PASS |" in content
