"""Tests for v0.4 features: max_cost_usd, Python plugins, init command, and cache CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchpress.assertions import evaluate_assertion
from benchpress.cache import SQLiteCache, clear_cache, get_cache_stats
from benchpress.cli import app
from benchpress.loader import SuiteLoadError, load_suite
from benchpress.providers.base import BaseProvider
from benchpress.runner import RunOptions, run_suite
from benchpress.schema import AssertionSpec, ProviderRequest, ProviderResponse

runner = CliRunner()


def test_max_cost_usd_assertion(tmp_path: Path) -> None:
    cheap = ProviderResponse(text="ok", estimated_cost_usd=0.0005)
    expensive = ProviderResponse(text="ok", estimated_cost_usd=0.02)
    unknown = ProviderResponse(text="ok", estimated_cost_usd=None)

    spec = AssertionSpec(type="max_cost_usd", limit=0.001)
    assert evaluate_assertion(spec, cheap, tmp_path).passed is True
    fail_res = evaluate_assertion(spec, expensive, tmp_path)
    assert fail_res.passed is False
    assert "Cost budget exceeded" in fail_res.message
    unknown_res = evaluate_assertion(spec, unknown, tmp_path)
    assert unknown_res.passed is False
    assert "unavailable" in unknown_res.message

    with pytest.raises(ValueError, match=">= 0"):
        AssertionSpec(type="max_cost_usd", limit=-0.01)


def test_python_plugin_assertion_modes_and_errors(tmp_path: Path) -> None:
    plugin = tmp_path / "checks.py"
    plugin.write_text(
        """
from benchpress.schema import AssertionResult

def check_bool(response):
    return "refund" in response.text.lower()

def check_with_params(response, params):
    min_words = params.get("min_words", 1)
    count = len(response.text.split())
    return (count >= min_words, f"Word count {count} vs min {min_words}")

def check_result_obj(response):
    return AssertionResult(
        assertion_type="python",
        passed=response.total_tokens < 50,
        target="custom_tokens",
        message="Custom token verdict",
    )

def check_raises(response):
    raise RuntimeError("plugin boom")

def check_bad_return(response):
    return 12345
""",
        encoding="utf-8",
    )

    resp = ProviderResponse(text="Your refund is confirmed today.", total_tokens=20)
    assert evaluate_assertion(
        AssertionSpec(type="python", file="checks.py:check_bool"), resp, tmp_path
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="python", file="checks.py:check_bool"),
        ProviderResponse(text="hello"),
        tmp_path,
    ).passed is False

    param_pass = evaluate_assertion(
        AssertionSpec(
            type="python", file="checks.py:check_with_params", params={"min_words": 4}
        ),
        resp,
        tmp_path,
    )
    assert param_pass.passed is True
    param_fail = evaluate_assertion(
        AssertionSpec(
            type="python", file="checks.py:check_with_params", params={"min_words": 10}
        ),
        resp,
        tmp_path,
    )
    assert param_fail.passed is False
    assert "Word count 5 vs min 10" in param_fail.message

    obj_res = evaluate_assertion(
        AssertionSpec(type="python", file="checks.py:check_result_obj"), resp, tmp_path
    )
    assert obj_res.passed is True
    assert obj_res.message == "Custom token verdict"

    err_res = evaluate_assertion(
        AssertionSpec(type="python", file="checks.py:check_raises"), resp, tmp_path
    )
    assert err_res.passed is False
    assert "RuntimeError: plugin boom" in err_res.message

    bad_ret = evaluate_assertion(
        AssertionSpec(type="python", file="checks.py:check_bad_return"), resp, tmp_path
    )
    assert bad_ret.passed is False
    assert "Unsupported return type" in bad_ret.message

    missing_fn = evaluate_assertion(
        AssertionSpec(type="python", file="checks.py:no_such_func"), resp, tmp_path
    )
    assert missing_fn.passed is False
    assert "not found" in missing_fn.message

    with pytest.raises(ValueError, match="path/to/checks.py:func_name"):
        AssertionSpec(type="python", file="checks.py")


async def test_python_plugin_and_max_cost_in_yaml_suite(tmp_path: Path) -> None:
    (tmp_path / "checks.py").write_text(
        "def starts_with_ok(response):\n    return response.text.startswith('OK')\n",
        encoding="utf-8",
    )
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        """
name: "Plugin Suite"
provider: "ollama"
model: "llama3.2"
cases:
  - id: "c1"
    input: "hi"
    assert:
      - type: "python"
        file: "checks.py:starts_with_ok"
      - type: "max_cost_usd"
        limit: 0.001
""",
        encoding="utf-8",
    )
    loaded = load_suite(suite_file)

    class StubProvider(BaseProvider):
        async def complete(self, request: ProviderRequest) -> ProviderResponse:
            return ProviderResponse(text="OK done", estimated_cost_usd=0.0, total_tokens=5)

    res = await run_suite(loaded, RunOptions(no_cache=True), provider=StubProvider())
    assert res.all_passed is True

    missing_plugin_suite = tmp_path / "bad.yaml"
    missing_plugin_suite.write_text(
        """
name: "Bad Plugin"
provider: "ollama"
model: "llama3.2"
cases:
  - id: "c1"
    input: "hi"
    assert:
      - type: "python"
        file: "missing.py:check"
""",
        encoding="utf-8",
    )
    with pytest.raises(SuiteLoadError, match="python assertion file not found"):
        load_suite(missing_plugin_suite)


def test_cli_init_command(tmp_path: Path) -> None:
    target = tmp_path / "my_project"
    res = runner.invoke(app, ["init", str(target), "--provider", "ollama"])
    assert res.exit_code == 0

    suite_path = target / "evals" / "sample_suite.yaml"
    assert suite_path.is_file()
    assert (target / "prompts" / "system.md").is_file()
    assert (target / "schemas" / "output.json").is_file()

    loaded = load_suite(suite_path)
    assert loaded.spec.provider == "ollama"
    assert loaded.spec.model == "llama3.2"

    # Refuse overwrite without --force
    res_refuse = runner.invoke(app, ["init", str(target)])
    assert res_refuse.exit_code == 2
    assert "Refusing to overwrite" in res_refuse.output

    # Overwrite succeeds with --force
    res_force = runner.invoke(app, ["init", str(target), "--provider", "openai", "--force"])
    assert res_force.exit_code == 0
    assert load_suite(suite_path).spec.provider == "openai"

    # Unsupported provider rejected
    res_bad = runner.invoke(app, ["init", str(tmp_path / "x"), "--provider", "invalid"])
    assert res_bad.exit_code == 2


def test_cache_stats_and_clear_cli(tmp_path: Path) -> None:
    state_dir = tmp_path / ".benchpress"
    db_path = state_dir / "cache.db"

    # Missing DB must not be created
    stats_empty = get_cache_stats(db_path)
    assert stats_empty.exists is False
    assert stats_empty.entry_count == 0
    assert not db_path.exists()
    assert clear_cache(db_path) == 0

    res_missing = runner.invoke(app, ["cache", "stats", "--state-dir", str(state_dir)])
    assert res_missing.exit_code == 0
    assert "Entries: 0" in res_missing.output

    with SQLiteCache(db_path) as cache:
        cache.set("k1", ProviderResponse(text="a"), provider="openai", model="gpt-4o-mini")
        cache.set("k2", ProviderResponse(text="b"), provider="openai", model="gpt-4o-mini")
        cache.set("k3", ProviderResponse(text="c"), provider="ollama", model="llama3.2")

    res_stats = runner.invoke(app, ["cache", "stats", "--state-dir", str(state_dir)])
    assert res_stats.exit_code == 0
    assert "Entries: 3" in res_stats.output
    assert "openai/gpt-4o-mini: 2" in res_stats.output
    assert "ollama/llama3.2: 1" in res_stats.output

    res_clear = runner.invoke(app, ["cache", "clear", "--state-dir", str(state_dir)])
    assert res_clear.exit_code == 0
    assert "Cleared 3 cached response(s)" in res_clear.output

    assert get_cache_stats(db_path).entry_count == 0
