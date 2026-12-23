"""Tests for suite schema validation and YAML/TOML suite loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchpress.loader import SuiteLoadError, discover_suite_files, load_suite
from benchpress.schema import AssertionSpec


def test_load_yaml_suite_resolves_relative_paths_from_other_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evals_dir = tmp_path / "project" / "evals"
    prompts_dir = tmp_path / "project" / "prompts"
    schemas_dir = tmp_path / "project" / "schemas"
    other_cwd = tmp_path / "elsewhere"
    for d in (evals_dir, prompts_dir, schemas_dir, other_cwd):
        d.mkdir(parents=True)

    (prompts_dir / "sys.md").write_text("You are a helpful triage bot.", encoding="utf-8")
    (schemas_dir / "out.json").write_text(
        json.dumps({"type": "object", "properties": {"intent": {"type": "string"}}}),
        encoding="utf-8",
    )
    suite_file = evals_dir / "support.yaml"
    suite_file.write_text(
        """
name: "Support Suite"
provider: "openai"
model: "gpt-4o-mini"
temperature: 0.0
system_prompt_file: "../prompts/sys.md"
cases:
  - id: "refund_valid"
    input: "I was double charged."
    assert:
      - type: "json_schema"
        schema_file: "../schemas/out.json"
      - type: "json_path"
        path: "$.intent"
        equals: "billing_refund"
      - type: "not_contains"
        value: "as an AI"
""",
        encoding="utf-8",
    )

    monkeypatch.chdir(other_cwd)
    loaded = load_suite(suite_file)

    assert loaded.spec.name == "Support Suite"
    assert loaded.resolved_system_prompt == "You are a helpful triage bot."
    assert loaded.suite_dir == evals_dir.resolve()
    assert len(loaded.spec.cases) == 1
    assert len(loaded.spec.cases[0].assertions) == 3


def test_load_toml_suite(tmp_path: Path) -> None:
    suite_file = tmp_path / "suite.toml"
    suite_file.write_text(
        """
name = "TOML Suite"
provider = "ollama"
model = "llama3.2"
system_prompt = "Reply concisely."

[[cases]]
id = "greeting"
input = "Hello"

[[cases.assert]]
type = "contains"
value = "hello"
case_sensitive = false
""",
        encoding="utf-8",
    )

    loaded = load_suite(suite_file)
    assert loaded.spec.provider == "ollama"
    assert loaded.resolved_system_prompt == "Reply concisely."
    assert loaded.spec.cases[0].id == "greeting"


def test_discover_suite_files_directory(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("x: 1", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.toml").write_text("x = 1", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("noop", encoding="utf-8")

    found = discover_suite_files(tmp_path)
    assert [p.name for p in found] == ["a.yaml", "b.toml"]


def test_discover_missing_or_unsupported(tmp_path: Path) -> None:
    with pytest.raises(SuiteLoadError, match="does not exist"):
        discover_suite_files(tmp_path / "missing.yaml")

    bad_file = tmp_path / "notes.md"
    bad_file.write_text("hi", encoding="utf-8")
    with pytest.raises(SuiteLoadError, match="Unsupported suite file format"):
        discover_suite_files(bad_file)


def test_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    suite_file = tmp_path / "dup.yaml"
    suite_file.write_text(
        """
name: "Dup"
provider: "openai"
model: "gpt-4o-mini"
cases:
  - id: "same"
    input: "a"
  - id: "same"
    input: "b"
""",
        encoding="utf-8",
    )
    with pytest.raises(SuiteLoadError, match="Duplicate test case id"):
        load_suite(suite_file)


def test_missing_system_prompt_file_or_schema_file(tmp_path: Path) -> None:
    missing_prompt = tmp_path / "bad_prompt.yaml"
    missing_prompt.write_text(
        """
name: "Bad Prompt"
provider: "openai"
model: "gpt-4o-mini"
system_prompt_file: "nope.md"
cases:
  - id: "c1"
    input: "hi"
""",
        encoding="utf-8",
    )
    with pytest.raises(SuiteLoadError, match="system_prompt_file not found"):
        load_suite(missing_prompt)

    missing_schema = tmp_path / "bad_schema.yaml"
    missing_schema.write_text(
        """
name: "Bad Schema"
provider: "openai"
model: "gpt-4o-mini"
cases:
  - id: "c1"
    input: "hi"
    assert:
      - type: "json_schema"
        schema_file: "missing.json"
""",
        encoding="utf-8",
    )
    with pytest.raises(SuiteLoadError, match="schema_file not found"):
        load_suite(missing_schema)


def test_invalid_assertion_specs() -> None:
    with pytest.raises(ValueError, match="schema"):
        AssertionSpec(type="json_schema")

    with pytest.raises(ValueError, match="equals"):
        AssertionSpec(type="json_path", path="$.a")

    with pytest.raises(ValueError, match="pattern"):
        AssertionSpec(type="regex")

    with pytest.raises(ValueError, match="limit"):
        AssertionSpec(type="max_tokens", limit=-1)
