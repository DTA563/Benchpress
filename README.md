# Benchpress

[![CI](https://github.com/DTA563/Benchpress/actions/workflows/ci.yml/badge.svg)](https://github.com/DTA563/Benchpress/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/benchpress-ai.svg)](https://pypi.org/project/benchpress-ai/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/benchpress-ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Local-first CLI regression runner for AI prompts, system instructions, JSON schemas, and agent tool calls.

Catch output drift, broken JSON schemas, wrong tool calls, and token-cost creep right in Git without paid SaaS dashboards or telemetry.

![Benchpress Terminal Demo](assets/demo.svg)

New to Benchpress? Read the plain-English [Walkthrough Guide](walkthrough.md).

## Why Benchpress?

| Capability | Benchpress (`benchpress-ai`) | Hosted Eval SaaS Platforms |
| :--- | :--- | :--- |
| Where prompts & data live | Strictly local in your Git repo | Uploaded to third-party servers |
| Telemetry & accounts | Zero telemetry, zero signups | Account required, seat-based pricing |
| Offline assertion iteration | Built-in SQLite cache (`--cached`) | Usually requires live API calls |
| Runtime & dependencies | Lean Python + direct `httpx` (no SDK bloat) | Heavy Node/Python SDK stacks |
| Agent integration | `--format json`, `SKILL.md`, `llms.txt` | Dashboard-first |
| Supply-chain provenance | PyPI Trusted Publishing (OIDC) | Varies |

## Installation

The PyPI distribution is **`benchpress-ai`**, and the installed command is **`benchpress`**.

With `pip`:

```bash
pip install benchpress-ai
```

With `uv`:

```bash
uv tool install benchpress-ai
# or run once without installing:
uvx --from benchpress-ai benchpress run
```

From source:

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Quickstart

```bash
# Scaffold starter evals/, prompts/, and schemas/ in any repo
benchpress init --provider openai

# Run all suites under ./evals/ (auto-loads local .env if present)
benchpress run

# Run strictly offline using cached responses (zero API calls)
benchpress run evals/ --cached

# Emit machine-readable JSON (ideal for AI agents and CI scripts)
benchpress run evals/ --diff --format json

# Inspect or clear the local SQLite response cache
benchpress cache stats
benchpress cache clear

# Save and compare against Git-tracked golden baselines
benchpress run evals/ --update-baseline
benchpress run evals/ --diff

# Write a GitHub Actions job summary report
benchpress run evals/ --github-summary "$GITHUB_STEP_SUMMARY"

# Compare multiple models side-by-side using a matrix suite
benchpress run examples/evals/model_matrix.yaml
```

## For AI Coding Agents (Antigravity, Claude Code, Codex, Cursor)

Install the cross-agent Benchpress skill so your coding agent knows when and how to run prompt regression checks:

```bash
npx skills add DTA563/Benchpress
```

- **Agent reference:** Fetch [llms.txt](llms.txt) for a compact single-file summary of every CLI flag, suite field, assertion type, and exit code.
- **Structured output:** Use `benchpress run --format json --diff` for clean, ANSI-free JSON containing `all_passed`, `summary`, failing assertions, and `baseline_delta`.
- **Drop-in repo rule** (add these 3 lines to `AGENTS.md` or `CLAUDE.md`):

```markdown
## Prompt Regression Checks
- Whenever you edit files under `prompts/`, `schemas/`, or agent instructions, run `benchpress run evals/ --diff --format json`.
- Fix any `[REGRESSION]`, schema break, or token-budget failure before committing (never read or commit `.env` secrets).
```

## GitHub Actions CI Snippet

```yaml
name: Prompt Regressions
on: [pull_request]
jobs:
  evals:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install benchpress-ai
      - env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: benchpress run evals/ --diff --github-summary "$GITHUB_STEP_SUMMARY"
```

## Features (v0.5)

- **One-command setup:** Scaffold `evals/`, `prompts/`, and `schemas/` starter files with `benchpress init`.
- **Git-tracked suites:** Define prompt regression tests in clean YAML or TOML files next to your code.
- **Built-in `.env` auto-loading:** Non-empty keys in a local gitignored `.env` load automatically on `benchpress run` (shell env vars take precedence).
- **Zero-cost offline mode:** Local SQLite cache (`.benchpress/cache.db`) keyed by `SHA256(provider, base_url, model, temperature, system_prompt, input, tools, max_tokens)`. Edit one character in a system prompt file and the cache invalidates automatically.
- **Golden baselines and diffing:** Save deterministic baseline JSON files under `.benchpress/baselines/` with `--update-baseline`, then flag regressions, token deltas, and unified output diffs with `--diff` (per-model baselines for matrix suites).
- **Machine-readable output:** `--format json` / `-f json` for AI agents and CI pipelines.
- **Async concurrency:** Run cases and matrix models in parallel with `--jobs N`.
- **Multi-provider support:** Direct `httpx` providers for `openai`, `ollama`, `openai_compatible`, `anthropic`, and `gemini`.
- **Multi-model matrix testing:** Compare multiple models side-by-side with `models: [...]` and a Rich comparison table.
- **11 assertions:** `json_schema`, `json_path`, `regex`, `contains`, `not_contains`, `max_tokens`, `max_latency_ms`, `max_cost_usd`, `tool_called`, `python`, and cached `llm_judge`.
- **GitHub Actions summaries:** Export a Markdown summary table with `--github-summary <path>` (appends automatically when pointing at `GITHUB_STEP_SUMMARY`).
- **Strict JSON parsing:** `json_schema` and `json_path` validate raw model output by default so accidental markdown code fences get caught. Opt in with `strip_markdown_fences: true`.
- **Zero telemetry:** Prompts and metrics never leave your machine except to your configured model endpoint.

## Example Suite

See [examples/evals/support_agent.yaml](examples/evals/support_agent.yaml):

```yaml
name: "Customer Support Triage Agent"
provider: "openai"
model: "gpt-4o-mini"
temperature: 0.0
system_prompt_file: "../prompts/triage_system.md"

cases:
  - id: "refund_request_valid"
    input: "I was double charged for order #9921, please refund one."
    assert:
      - type: "json_schema"
        schema_file: "../schemas/triage_output.json"
      - type: "json_path"
        path: "$.intent"
        equals: "billing_refund"
      - type: "max_tokens"
        limit: 250
      - type: "not_contains"
        value: "as an AI language model"
```

## Providers

Set the matching API key in your environment or a local gitignored `.env` (or override `api_key_env` / `base_url` in the suite):

- `openai`, `openai_compatible`: `OPENAI_API_KEY` (default `gpt-4o-mini`)
- `ollama`: no API key required (defaults to `http://localhost:11434`, `llama3.2`)
- `anthropic`: `ANTHROPIC_API_KEY` (default `claude-3-5-haiku-latest`)
- `gemini`: `GEMINI_API_KEY` or `GOOGLE_API_KEY` (default `gemini-3.5-flash-lite`)

## Assertions

- `json_schema`: Validate output JSON against an inline `schema` or `schema_file`.
- `json_path`: Query JSON output with `path` and assert `equals`, `contains`, `not_contains`, `exists`, or `regex`.
- `regex`: Match output text against a `pattern` with optional `flags`.
- `contains` / `not_contains`: Substring checks against output text.
- `max_tokens` / `max_latency_ms` / `max_cost_usd`: Enforce token, latency, and estimated USD cost budgets with `limit`.
- `tool_called`: Verify a tool `name` was (or was not) called, with optional `called`, `arguments`, `arguments_subset`, `min_calls`, and `max_calls`.
- `python`: Run a custom Python check specified as `file: "path/to/checks.py:func_name"` with optional `params`. Return `bool`, `(bool, str)`, or `AssertionResult`.
- `llm_judge`: Optional rubric evaluation using a JSON verdict (`{"pass": bool, "reason": str}`), with optional `provider`/`model` override and automatic SQLite caching for offline `--cached` runs.

## Documentation & Trust

- [Walkthrough Guide (Plain English)](walkthrough.md)
- [LLM / Agent Reference (`llms.txt`)](llms.txt)
- [Security Policy & OIDC Provenance](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [Contributing Guide](CONTRIBUTING.md)

## Development & Testing

All unit tests run offline with mocked HTTP calls (`respx`):

```bash
pytest -v
ruff check benchpress tests
```

## Roadmap

- **v0.1 (Done):** YAML/TOML suite runner, OpenAI-compatible + Ollama provider, 7 deterministic assertions, SQLite response cache, Rich terminal output.
- **v0.2 (Done):** Native Anthropic and Gemini providers, Git-tracked golden baselines (`--diff`, `--update-baseline`), `tool_called` assertion, GitHub Actions Markdown summary export.
- **v0.3 (Done):** Optional cached `llm_judge` rubric assertion and multi-model matrix testing (`models: [...]`) with comparison table and per-model baselines.
- **v0.4 (Done):** `benchpress init`, custom `python` plugins, `max_cost_usd`, `benchpress cache stats` / `clear`, built-in `.env` auto-loading, `gemini-3.5-flash-lite` default, MIT `LICENSE`, PyPI Trusted Publishing (`benchpress-ai`), and [walkthrough.md](walkthrough.md).
- **v0.5 (Done):** `--format json` output for agents and CI, cross-agent `SKILL.md`, `llms.txt`, terminal demo SVG, `SECURITY.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, and upgraded `README.md`.
