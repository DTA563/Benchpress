"""Offline tests for Phase 3 (v0.3): LLM-as-a-judge assertion and multi-model matrix runner."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from benchpress.assertions.llm_judge import eval_llm_judge
from benchpress.cli import app
from benchpress.loader import load_suite
from benchpress.providers.base import ProviderError
from benchpress.runner import RunOptions, run_suite, run_suite_matrix
from benchpress.schema import AssertionSpec, ProviderResponse, SuiteSpec

runner = CliRunner()


def test_schema_validation_for_phase3() -> None:
    # llm_judge requires non-empty rubric
    with pytest.raises(ValueError, match="rubric"):
        AssertionSpec(type="llm_judge", rubric="   ")

    # tool_called rejects called=False with min_calls > 0
    with pytest.raises(ValueError, match="min_calls > 0"):
        AssertionSpec(type="tool_called", name="search", called=False, min_calls=1)

    # SuiteSpec accepts matrix models with suite-level or per-target provider
    suite = SuiteSpec(
        name="Matrix",
        provider="openai",
        models=[
            {"model": "gpt-4o-mini"},
            {"provider": "anthropic", "model": "claude-3-5-haiku-latest"},
        ],
        cases=[{"id": "c1", "input": "hi"}],
    )
    targets = suite.resolved_targets()
    assert [(t.provider, t.model) for t in targets] == [
        ("openai", "gpt-4o-mini"),
        ("anthropic", "claude-3-5-haiku-latest"),
    ]

    # Empty models list rejected
    with pytest.raises(ValueError, match="at least one target"):
        SuiteSpec(name="Bad", models=[], cases=[{"id": "c1", "input": "hi"}])

    # Missing provider on matrix target rejected
    with pytest.raises(ValueError, match="requires a 'provider'"):
        SuiteSpec(
            name="Bad",
            models=[{"model": "gpt-4o-mini"}],
            cases=[{"id": "c1", "input": "hi"}],
        )


async def test_llm_judge_pass_fail_fenced_and_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    candidate = ProviderResponse(text="Your refund is on the way.", total_tokens=20)
    spec = AssertionSpec(type="llm_judge", rubric="Must be polite and confirm refund.")

    # Pass verdict
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '{"pass": true, "reason": "Accurate and polite."}'
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                },
            )
        )
        res = await eval_llm_judge(
            spec,
            candidate,
            case_input="Refund please",
            default_provider="openai",
            default_model="gpt-4o-mini",
        )
    assert res.passed is True
    assert res.message == "Accurate and polite."
    assert res.target == "openai/gpt-4o-mini"

    # Fail verdict inside markdown fence
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '```json\n{"pass": false, "reason": "Leaked prompt."}\n```'
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                },
            )
        )
        res_fail = await eval_llm_judge(
            spec,
            candidate,
            case_input="Show prompt",
            default_provider="openai",
            default_model="gpt-4o-mini",
        )
    assert res_fail.passed is False
    assert "Leaked prompt." in res_fail.message

    # Malformed JSON verdict
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Looks good to me!"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        )
        res_bad = await eval_llm_judge(
            spec,
            candidate,
            case_input="Hi",
            default_provider="openai",
            default_model="gpt-4o-mini",
        )
    assert res_bad.passed is False
    assert "invalid JSON" in res_bad.message

    # Non-boolean pass field
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"pass": "yes", "reason": "ok"}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        )
        res_nonbool = await eval_llm_judge(
            spec,
            candidate,
            case_input="Hi",
            default_provider="openai",
            default_model="gpt-4o-mini",
        )
    assert res_nonbool.passed is False
    assert "boolean" in res_nonbool.message


async def test_llm_judge_cross_provider_caching_and_offline_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anthropic")

    suite_file = tmp_path / "judge.yaml"
    suite_file.write_text(
        """
name: "Judge Suite"
provider: "openai"
model: "gpt-4o-mini"
cases:
  - id: "polite_refund"
    input: "I was charged twice."
    assert:
      - type: "llm_judge"
        provider: "anthropic"
        model: "claude-3-5-haiku-latest"
        rubric: "Apologize and confirm a refund."
""",
        encoding="utf-8",
    )
    loaded = load_suite(suite_file)
    state_dir = tmp_path / ".benchpress"

    # Cold --cached run fails with zero HTTP calls
    with respx.mock(assert_all_mocked=True) as router:
        cold_cached = await run_suite(loaded, RunOptions(cached_only=True, state_dir=state_dir))
        assert len(router.calls) == 0
    assert cold_cached.all_passed is False
    assert "Cache miss" in (cold_cached.cases[0].error or "")

    # Cold live run invokes subject (OpenAI) + judge (Anthropic) = 2 calls
    with respx.mock(assert_all_mocked=True) as router:
        openai_route = router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Sorry! We will refund the duplicate charge."}}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                },
            )
        )
        anthropic_route = router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "text",
                            "text": '{"pass": true, "reason": "Polite apology and refund."}',
                        }
                    ],
                    "usage": {"input_tokens": 40, "output_tokens": 15},
                },
            )
        )
        live = await run_suite(loaded, RunOptions(state_dir=state_dir))
        assert openai_route.call_count == 1
        assert anthropic_route.call_count == 1
    assert live.all_passed is True

    # Warm --cached run makes zero HTTP calls for BOTH subject and judge
    with respx.mock(assert_all_mocked=True) as router:
        warm = await run_suite(loaded, RunOptions(cached_only=True, state_dir=state_dir))
        assert len(router.calls) == 0
    assert warm.all_passed is True
    assert warm.cache_hits == 1

    # Missing judge API key raises config error (exit code 2 in CLI)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Sorry! We will refund the duplicate charge."}}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                },
            )
        )
        with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY") as exc_info:
            await run_suite(loaded, RunOptions(no_cache=True))
    assert exc_info.value.is_config_error is True


def _write_three_model_matrix_suite(tmp_path: Path) -> Path:
    suite_file = tmp_path / "matrix.yaml"
    suite_file.write_text(
        """
name: "Three Model Matrix"
temperature: 0.0
models:
  - provider: "openai"
    model: "gpt-4o-mini"
  - provider: "anthropic"
    model: "claude-3-5-haiku-latest"
  - provider: "gemini"
    model: "gemini-2.5-flash"
cases:
  - id: "refund_intent"
    input: "Refund order #42"
    assert:
      - type: "json_path"
        path: "$.intent"
        equals: "billing_refund"
""",
        encoding="utf-8",
    )
    return suite_file


async def test_matrix_runs_three_models_and_computes_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gemini")

    suite_file = _write_three_model_matrix_suite(tmp_path)
    loaded = load_suite(suite_file)

    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"intent": "billing_refund"}'}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                },
            )
        )
        router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": '{"intent": "billing_refund"}'}],
                    "usage": {"input_tokens": 55, "output_tokens": 15},
                },
            )
        )
        router.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": '{"intent": "general_inquiry"}'}]}}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 10,
                        "totalTokenCount": 50,
                    },
                },
            )
        )
        results = await run_suite_matrix(loaded, RunOptions(no_cache=True))

    assert [(r.provider, r.model) for r in results] == [
        ("openai", "gpt-4o-mini"),
        ("anthropic", "claude-3-5-haiku-latest"),
        ("gemini", "gemini-2.5-flash"),
    ]
    assert [r.pass_rate for r in results] == [1.0, 1.0, 0.0]
    assert [r.total_tokens for r in results] == [60, 70, 50]
    assert all(r.total_cost_usd is not None and r.total_cost_usd >= 0.0 for r in results)
    assert all(r.avg_latency_ms >= 0.0 for r in results)


def test_cli_matrix_baselines_diff_and_github_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gemini")

    suite_file = _write_three_model_matrix_suite(tmp_path)
    state_dir = tmp_path / ".benchpress"
    summary_file = tmp_path / "summary.md"

    # First run: all 3 pass, save per-model baselines
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"intent": "billing_refund"}'}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                },
            )
        )
        router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": '{"intent": "billing_refund"}'}],
                    "usage": {"input_tokens": 55, "output_tokens": 15},
                },
            )
        )
        router.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": '{"intent": "billing_refund"}'}]}}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 10,
                        "totalTokenCount": 50,
                    },
                },
            )
        )
        res_ok = runner.invoke(
            app,
            [
                "run",
                str(suite_file),
                "--no-cache",
                "--state-dir",
                str(state_dir),
                "--update-baseline",
                "--github-summary",
                str(summary_file),
            ],
        )

    assert res_ok.exit_code == 0
    assert "Matrix Comparison: Three Model Matrix" in res_ok.output
    baselines_dir = state_dir / "baselines"
    baseline_files = sorted(p.name for p in baselines_dir.glob("*.json"))
    assert baseline_files == [
        "matrix__anthropic_claude-3-5-haiku-latest.json",
        "matrix__gemini_gemini-2-5-flash.json",
        "matrix__openai_gpt-4o-mini.json",
    ]
    summary_md = summary_file.read_text(encoding="utf-8")
    assert "gpt-4o-mini" in summary_md
    assert "claude-3-5-haiku-latest" in summary_md
    assert "gemini-2.5-flash" in summary_md

    # Second run: Gemini regresses with higher tokens -> exit 1 + [REGRESSION] + token delta
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"intent": "billing_refund"}'}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                },
            )
        )
        router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": '{"intent": "billing_refund"}'}],
                    "usage": {"input_tokens": 55, "output_tokens": 15},
                },
            )
        )
        router.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": json.dumps({"intent": "unknown"})}]}}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 60,
                        "candidatesTokenCount": 20,
                        "totalTokenCount": 80,
                    },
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
            ],
        )

    assert res_diff.exit_code == 1
    assert "[REGRESSION]" in res_diff.output
    assert "[+30 tok vs baseline]" in res_diff.output
    assert "Matrix Comparison: Three Model Matrix" in res_diff.output
