"""Tests for built-in .env loading and CLI integration."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from benchpress.cli import app
from benchpress.env import load_dotenv

runner = CliRunner()


def test_load_dotenv_parsing_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        """
# Comment line
GEMINI_API_KEY="gem-secret"
export OPENAI_API_KEY='oa-secret'
ANTHROPIC_API_KEY=
EXISTING_KEY=from_dotenv
WITH_COMMENT=abc123 # trailing note
""",
        encoding="utf-8",
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("WITH_COMMENT", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "from_shell")

    assert load_dotenv(env_file) is True

    import os

    assert os.environ["GEMINI_API_KEY"] == "gem-secret"
    assert os.environ["OPENAI_API_KEY"] == "oa-secret"
    assert "ANTHROPIC_API_KEY" not in os.environ
    assert os.environ["EXISTING_KEY"] == "from_shell"
    assert os.environ["WITH_COMMENT"] == "abc123"


def test_load_dotenv_missing_file_returns_false(tmp_path: Path) -> None:
    assert load_dotenv(tmp_path / "does_not_exist.env") is False


def test_cli_run_loads_key_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-from-dotenv\n", encoding="utf-8")
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        """
name: "Dotenv Suite"
provider: "openai"
model: "gpt-4o-mini"
cases:
  - id: "c1"
    input: "hi"
    assert:
      - type: "contains"
        value: "hello"
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    with respx.mock(assert_all_mocked=True) as router:
        route = router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "hello world"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                },
            )
        )
        result = runner.invoke(app, ["run", str(suite_file), "--no-cache"])

    assert result.exit_code == 0
    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer sk-from-dotenv"
