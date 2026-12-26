# Changelog

All notable changes to Benchpress (`benchpress-ai`) are documented in this file.

## [0.5.0] - 2026-12-26

### Added
- Machine-readable `--format json` / `-f json` output on `benchpress run` for AI coding agents and CI automation (strips bulky `response.raw` blobs).
- Cross-agent skill at `.agents/skills/benchpress/SKILL.md` for Antigravity, Claude Code, Codex, and Cursor (`npx skills add DTA563/Benchpress`).
- Root `llms.txt` reference for instant agent discovery.
- Terminal demo SVG (`assets/demo.svg`), `SECURITY.md`, `CHANGELOG.md`, and `CONTRIBUTING.md`.

### Changed
- Updated `README.md` with PyPI/CI/Python/MIT badges, demo SVG, `benchpress-ai` install commands, comparison table, AI agent snippet, and copy-paste GitHub Actions CI snippet.
- Updated `walkthrough.md` to clarify the `benchpress-ai` package name, `.env` auto-loading, and JSON output option.

## [0.4.1] - 2026-12-23

### Added
- Zero-dependency local `.env` auto-loader (`benchpress/env.py`) invoked on `benchpress run`.

### Fixed
- Updated default Gemini model from `gemini-2.5-flash` (unavailable to new keys) to `gemini-3.5-flash-lite` and added its local pricing estimate.

## [0.4.0] - 2026-12-23

### Added
- `benchpress init` command to scaffold `evals/`, `prompts/`, and `schemas/`.
- Custom Python assertion plugins (`type: "python"`, `file: "checks.py:func_name"`, optional `params`).
- `max_cost_usd` budget assertion.
- `benchpress cache stats` and `benchpress cache clear` commands.
- Plain-English `walkthrough.md`, MIT `LICENSE`, and PyPI Trusted Publishing workflow (`publish.yml`).

### Changed
- Renamed PyPI distribution to `benchpress-ai` (CLI executable remains `benchpress`).

## [0.3.0] - 2026-12-23

### Added
- Cached `llm_judge` rubric assertion with optional cross-provider overrides.
- Multi-model matrix testing (`models: [...]`) with side-by-side Rich comparison table and per-model baseline files.
- GitHub Actions CI workflow (Python 3.11 to 3.13, `ruff`, `pytest`).

## [0.2.0] - 2026-12-23

### Added
- Native Anthropic Messages API and Gemini `generateContent` async providers.
- Git-tracked golden baselines (`--update-baseline`, `--diff`) with token deltas, `[REGRESSION]` tags, and unified diffs.
- Deterministic `tool_called` assertion.
- GitHub Actions Markdown summary reporter (`--github-summary`).

## [0.1.0] - 2026-12-23

### Added
- Initial MVP release: YAML/TOML suite loader with relative path resolution, OpenAI-compatible and Ollama async provider, SQLite response cache with offline `--cached` mode, `--jobs` concurrency limit, Rich terminal output, and 7 deterministic assertions (`json_schema`, `json_path`, `regex`, `contains`, `not_contains`, `max_tokens`, `max_latency_ms`).
