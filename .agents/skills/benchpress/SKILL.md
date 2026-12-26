---
name: benchpress
description: >-
  Run local-first prompt, JSON schema, agent tool-call, and model-matrix
  regression tests with Benchpress (`benchpress-ai`). Use whenever editing
  system prompts, LLM instructions, structured-output schemas, tool definitions,
  or comparing models across OpenAI, Anthropic, Gemini, or local Ollama.
---

# Benchpress (`benchpress-ai`)

Local-first, zero-telemetry CLI regression runner for AI prompts, JSON schemas, and agent tool calls.

## Installation

- `pip install benchpress-ai`
- `uv tool install benchpress-ai`
- One-off without global install: `uvx --from benchpress-ai benchpress run`

The PyPI package is **`benchpress-ai`**; the CLI executable is **`benchpress`**.

## When to Use

Trigger Benchpress whenever you:
- Edit a prompt file, system instruction, or agent `SKILL.md`
- Change a structured-output JSON schema or tool definition
- Switch or compare models (`openai`, `anthropic`, `gemini`, `ollama`)
- Need deterministic proof that an LLM change did not break format, tool calls, latency, tokens, or cost

## Standard Agent Workflow

1. **Scaffold once (if no `evals/` folder exists):**
   - `benchpress init --provider <openai|anthropic|gemini|ollama>`
   - Creates `evals/sample_suite.yaml`, `prompts/system.md`, and `schemas/output.json`.
   - Default Gemini model is `gemini-3.5-flash-lite` (avoid `gemini-2.5-flash` on new keys).
2. **Run with machine-readable JSON output:**
   - `benchpress run evals/ --format json --diff`
   - stdout is 100% pure JSON (no ANSI colors or tables) containing `all_passed`, `summary`, per-case `assertions`, `error`, and `baseline_delta` (`regression`, `token_delta`, `output_changed`, `diff_text`).
3. **Iterate on assertions offline at zero API cost:**
   - `benchpress run evals/ --cached --format json`
   - Uses `.benchpress/cache.db` (keyed by SHA-256 of provider, base URL, model, temperature, prompt text, input, tools, and max tokens). Makes zero network requests.
4. **Update golden baselines only after human approval or verified improvement:**
   - `benchpress run evals/ --update-baseline`
   - Writes deterministic sorted JSON to `.benchpress/baselines/<suite>.json` (track in Git).
5. **Inspect or clear cache when needed:**
   - `benchpress cache stats`
   - `benchpress cache clear`

## Exit Codes

- `0`: All cases passed
- `1`: One or more cases failed (assertion failure, runtime provider error, or offline `--cached` miss)
- `2`: Configuration error (missing file, invalid YAML/TOML/schema, bad flag, or missing API key)

## Security Rules (Mandatory)

- **Never** read, print, echo, log, copy, or commit secret values from `.env`.
- Ensure `.env`, `.env.*`, and `.benchpress/cache.db*` are in `.gitignore`.
- `benchpress run` automatically loads non-empty keys from a local `.env` in the current working directory (explicit shell environment variables take precedence).

## Assertion Types (11)

- `json_schema`: Validate output JSON against `schema` (inline) or `schema_file` (relative to suite). Strict by default; opt in with `strip_markdown_fences: true`.
- `json_path`: Query JSON via `path` with `equals`, `contains`, `not_contains`, `exists`, or `regex`.
- `regex`: Match output text against `pattern` with optional `flags`.
- `contains` / `not_contains`: Substring checks via `value` (optional `case_sensitive`).
- `max_tokens` / `max_latency_ms` / `max_cost_usd`: Enforce budgets with `limit`.
- `tool_called`: Assert tool `name` was or was not called (`called`, `arguments`, `arguments_subset`, `min_calls`, `max_calls`).
- `python`: Run a custom function via `file: "path/to/checks.py:func_name"` with optional `params`. Return `bool`, `(bool, str)`, or `AssertionResult`.
- `llm_judge`: Cached LLM rubric check returning `{"pass": bool, "reason": str}` (optional `provider`/`model` override).

## Matrix Suites

Replace top-level `provider`/`model` with `models: [{provider, model}, ...]` to test multiple models side-by-side. Matrix suites store separate per-model baseline files (`<suite>__<provider>_<model>.json`).
