# Contributing to Benchpress

Thank you for helping improve Benchpress (`benchpress-ai`).

## Local Setup

1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # macOS/Linux: source .venv/bin/activate
   pip install -e ".[dev]"
   ```
2. Run the offline test suite and linter:
   ```bash
   pytest -v
   ruff check benchpress tests
   ```

All automated tests run with zero API cost using `respx` in strict mode (`assert_all_mocked=True`). Never introduce outbound telemetry or require live API keys for unit tests.

## Pull Request Guidelines

- Keep pull requests focused on one logical change.
- Add or update unit tests for new behavior or bug fixes.
- Ensure `pytest -v` and `ruff check benchpress tests` both pass cleanly.
- Update `CHANGELOG.md`, `llms.txt`, and `.agents/skills/benchpress/SKILL.md` if CLI flags or assertion types change.
- Never commit `.env` files, API keys, or `.benchpress/cache.db*`.

## Architecture Overview

- `benchpress/schema.py`: Pydantic v2 models for suites, assertions, requests, responses, and results.
- `benchpress/loader.py`: YAML/TOML discovery and relative path resolution.
- `benchpress/cache.py`: Content-addressed WAL-mode SQLite cache and stats/clear helpers.
- `benchpress/providers/`: Direct `httpx` async providers (`openai_compat.py`, `anthropic.py`, `gemini.py`).
- `benchpress/assertions/`: Deterministic built-ins, `tool_called.py`, `python_plugin.py`, and cached `llm_judge.py`.
- `benchpress/reporters/`: Rich terminal (`terminal.py`), GitHub Markdown (`github.py`), and JSON (`json_reporter.py`).
- `benchpress/cli.py`: Typer CLI entry point (`run`, `init`, `cache`).
