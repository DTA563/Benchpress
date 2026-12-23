# Benchpress

Local-first CLI regression runner for AI prompts, system instructions, JSON schemas, and agent tool calls.

Catch output drift, broken JSON schemas, and token-cost creep right in Git without paid SaaS dashboards or telemetry.

New to Benchpress? Read the plain-English [Walkthrough Guide](walkthrough.md).

## Features (v0.4)

- **One-command setup:** Scaffold `evals/`, `prompts/`, and `schemas/` starter files with `benchpress init`.
- **Git-tracked suites:** Define prompt regression tests in clean YAML or TOML files next to your code.
- **Zero-cost offline mode:** Responses are stored in a local content-addressed SQLite cache (`.benchpress/cache.db`) keyed by `SHA256(provider, base_url, model, temperature, system_prompt, input, tools, max_tokens)`. Edit one character in a system prompt file and the cache invalidates automatically. Inspect or clear it with `benchpress cache stats` and `benchpress cache clear`.
- **Golden baselines and diffing:** Save deterministic baseline JSON files under `.benchpress/baselines/` with `--update-baseline`, then flag regressions, token deltas, and unified output diffs with `--diff` (supports per-model baselines for matrix suites).
- **Async concurrency:** Run cases and matrix models in parallel with `--jobs N`.
- **Multi-provider support:** Native providers for `openai`, `ollama`, `openai_compatible`, `anthropic`, and `gemini`.
- **Multi-model matrix testing:** Compare multiple models side-by-side with `models: [...]` and get a Rich comparison table showing pass rate, average latency, total tokens, estimated cost, and cache hits.
- **11 assertions (deterministic, custom Python plugins, and optional LLM judge):** `json_schema`, `json_path`, `regex`, `contains`, `not_contains`, `max_tokens`, `max_latency_ms`, `max_cost_usd`, `tool_called`, `python`, and cached `llm_judge`.
- **GitHub Actions summaries:** Export a clean Markdown summary table with `--github-summary <path>` (appends automatically when pointing at `GITHUB_STEP_SUMMARY`).
- **Strict JSON parsing:** `json_schema` and `json_path` validate raw model output by default so accidental markdown code fences get caught. Opt in with `strip_markdown_fences: true` if desired.
- **Zero telemetry:** Prompts and metrics never leave your machine except to your configured model endpoint.

## Installation

With `pip`:

```bash
pip install benchpress-ai
```

With `uv`:

```bash
uv tool install benchpress-ai
# or run directly:
uvx benchpress-ai run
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

# Run all suites under ./evals/
benchpress run

# Run the included example suite
export OPENAI_API_KEY="sk-..."   # PowerShell: $env:OPENAI_API_KEY = "sk-..."
benchpress run examples/evals/support_agent.yaml

# Run strictly offline using cached responses (zero API calls)
benchpress run examples/evals/support_agent.yaml --cached

# Inspect or clear the local SQLite response cache
benchpress cache stats
benchpress cache clear

# Bypass the cache completely or adjust concurrency
benchpress run examples/evals/support_agent.yaml --no-cache --jobs 3

# Save and compare against Git-tracked golden baselines
benchpress run examples/evals/support_agent.yaml --update-baseline
benchpress run examples/evals/support_agent.yaml --diff

# Write a GitHub Actions job summary report
benchpress run examples/evals/support_agent.yaml --github-summary "$GITHUB_STEP_SUMMARY"

# Compare multiple models side-by-side using a matrix suite
benchpress run examples/evals/model_matrix.yaml
```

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

Set the matching API key environment variable (or override `api_key_env` / `base_url` in the suite):

- `openai`, `openai_compatible`: `OPENAI_API_KEY`
- `ollama`: no API key required (defaults to `http://localhost:11434`)
- `anthropic`: `ANTHROPIC_API_KEY`
- `gemini`: `GEMINI_API_KEY` or `GOOGLE_API_KEY`

## Assertions

- `json_schema`: Validate output JSON against an inline `schema` or `schema_file`.
- `json_path`: Query JSON output with `path` and assert `equals`, `contains`, `not_contains`, `exists`, or `regex`.
- `regex`: Match output text against a `pattern` with optional `flags`.
- `contains` / `not_contains`: Substring checks against output text.
- `max_tokens` / `max_latency_ms` / `max_cost_usd`: Enforce token, latency, and estimated USD cost budgets with `limit`.
- `tool_called`: Verify a tool `name` was (or was not) called, with optional `called`, `arguments`, `arguments_subset`, `min_calls`, and `max_calls`.
- `python`: Run a custom Python check specified as `file: "path/to/checks.py:func_name"` with optional `params`. Return `bool`, `(bool, str)`, or `AssertionResult`.
- `llm_judge`: Optional rubric evaluation using a JSON verdict (`{"pass": bool, "reason": str}`), with optional `provider`/`model` override and automatic SQLite caching for offline `--cached` runs.

## Development & Testing

All unit tests run offline with mocked HTTP calls (`respx`):

```bash
pytest -v
ruff check benchpress tests
```

## Roadmap

- **v0.1 (MVP - Done):** YAML/TOML suite runner, OpenAI-compatible + Ollama provider, 7 deterministic assertions, SQLite response cache, Rich terminal output.
- **v0.2 (Done):** Native Anthropic and Gemini providers, Git-tracked golden baselines (`--diff`, `--update-baseline`), `tool_called` assertion, GitHub Actions Markdown summary export (`--github-summary`).
- **v0.3 (Done):** Optional cached LLM-as-a-judge rubric assertion (`llm_judge`) and multi-model matrix testing (`models: [...]`) with side-by-side comparison table and per-model baselines.
- **v0.4 (Done):** `benchpress init` scaffolding, custom `python` assertion plugins, `max_cost_usd` assertion, `benchpress cache stats` / `clear`, MIT `LICENSE`, PyPI Trusted Publishing workflow, and plain-English [walkthrough.md](walkthrough.md).
