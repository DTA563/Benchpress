"""Typer CLI entry point for Benchpress."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import typer
from rich.console import Console

from benchpress import __version__
from benchpress.baseline import (
    apply_baseline_diff,
    baseline_path_for,
    load_baseline,
    save_baseline,
)
from benchpress.cache import clear_cache, get_cache_stats
from benchpress.env import load_dotenv
from benchpress.loader import SuiteLoadError, discover_suite_files, load_suite
from benchpress.providers.base import ProviderError
from benchpress.reporters.github import write_github_summary
from benchpress.reporters.json_reporter import render_json_report
from benchpress.reporters.terminal import render_matrix_comparison, render_suite_result
from benchpress.runner import RunOptions, run_suite, run_suite_matrix
from benchpress.schema import SuiteResult

app = typer.Typer(
    name="benchpress",
    help="Local-first regression runner for AI prompts, system instructions, and tool schemas.",
    no_args_is_help=True,
)
cache_app = typer.Typer(
    help="Inspect or clear the local SQLite response cache.",
    no_args_is_help=True,
)
app.add_typer(cache_app, name="cache")

_DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
    "anthropic": "claude-3-5-haiku-latest",
    "gemini": "gemini-3.5-flash-lite",
}


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"benchpress {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show Benchpress version and exit.",
    ),
) -> None:
    """Benchpress CLI."""
    del version


@app.command("run")
def run_command(
    target: Path = typer.Argument(  # noqa: B008
        Path("evals"),
        help="Path to a YAML/TOML suite file or directory of suites.",
    ),
    jobs: int = typer.Option(
        5,
        "--jobs",
        "-j",
        min=1,
        help="Maximum number of test cases to execute concurrently.",
    ),
    cached: bool = typer.Option(
        False,
        "--cached",
        help="Run strictly offline using cached responses (zero API calls).",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Bypass reading and writing the local SQLite cache.",
    ),
    state_dir: Path = typer.Option(  # noqa: B008
        Path(".benchpress"),
        "--state-dir",
        help="Directory for Benchpress local cache and baselines.",
    ),
    diff: bool = typer.Option(
        False,
        "--diff",
        help="Compare results against saved golden baselines and print unified diffs.",
    ),
    update_baseline: bool = typer.Option(
        False,
        "--update-baseline",
        help="Save current suite results as the Git-tracked golden baseline.",
    ),
    github_summary: Path | None = typer.Option(  # noqa: B008
        None,
        "--github-summary",
        help="Write a GitHub-Flavored Markdown summary report to this path.",
    ),
    output_format: str = typer.Option(
        "terminal",
        "--format",
        "-f",
        help="Output format: terminal or json.",
    ),
) -> None:
    """Run one or more prompt regression test suites."""
    err_console = Console(stderr=True)
    out_console = Console()
    load_dotenv()

    fmt = output_format.lower().strip()
    if fmt not in {"terminal", "json"}:
        err_console.print(
            f"Error: unsupported format '{output_format}'. Choose 'terminal' or 'json'.",
            markup=False,
        )
        raise typer.Exit(code=2)
    is_json = fmt == "json"

    if cached and no_cache:
        err_console.print("Error: --cached and --no-cache cannot be used together.", markup=False)
        raise typer.Exit(code=2)

    try:
        suite_files = discover_suite_files(target)
        loaded_suites = [load_suite(path) for path in suite_files]
    except SuiteLoadError as exc:
        err_console.print(f"Configuration error: {exc}", markup=False)
        raise typer.Exit(code=2) from exc

    options = RunOptions(
        jobs=jobs,
        cached_only=cached,
        no_cache=no_cache,
        state_dir=state_dir,
    )

    any_failed = False
    all_results: list[SuiteResult] = []
    for index, loaded in enumerate(loaded_suites):
        if not is_json and index > 0:
            out_console.print()

        is_matrix = loaded.spec.models is not None
        try:
            if is_matrix:
                suite_results = asyncio.run(run_suite_matrix(loaded, options))
            else:
                suite_results = [asyncio.run(run_suite(loaded, options))]
        except ProviderError as exc:
            err_console.print(f"Provider error: {exc}", markup=False)
            raise typer.Exit(code=2) from exc

        for sub_index, result in enumerate(suite_results):
            if not is_json and sub_index > 0:
                out_console.print()
            model_suffix = f"{result.provider}_{result.model}" if is_matrix else None

            if diff:
                baseline = load_baseline(state_dir, result, model_suffix=model_suffix)
                if baseline is not None:
                    result = apply_baseline_diff(result, baseline)
                elif not is_json:
                    expected_path = baseline_path_for(
                        state_dir, result, model_suffix=model_suffix
                    )
                    out_console.print(
                        f"No baseline found at {expected_path}; skipping diff.",
                        style="dim",
                        markup=False,
                    )

            if not is_json:
                render_suite_result(result, console=out_console, show_diff=diff)

            if update_baseline:
                saved_path = save_baseline(state_dir, result, model_suffix=model_suffix)
                if not is_json:
                    out_console.print(
                        f"Saved baseline: {saved_path}",
                        style="dim",
                        markup=False,
                    )

            all_results.append(result)
            if not result.all_passed:
                any_failed = True

        if not is_json and is_matrix:
            render_matrix_comparison(suite_results, console=out_console)

    if github_summary is not None:
        env_summary = os.getenv("GITHUB_STEP_SUMMARY")
        should_append = bool(
            env_summary and github_summary.resolve() == Path(env_summary).resolve()
        )
        write_github_summary(all_results, github_summary, append=should_append)

    if is_json:
        typer.echo(render_json_report(all_results))

    raise typer.Exit(code=1 if any_failed else 0)


@app.command("init")
def init_command(
    directory: Path = typer.Argument(  # noqa: B008
        Path("."),
        help="Target directory where starter eval files will be created.",
    ),
    provider: str = typer.Option(
        "openai",
        "--provider",
        help="Default provider for the starter suite (openai, ollama, anthropic, gemini).",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="Default model name for the starter suite.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite starter files if they already exist.",
    ),
) -> None:
    """Scaffold a starter evals/, prompts/, and schemas/ setup in a repository."""
    err_console = Console(stderr=True)
    out_console = Console()

    normalized_provider = provider.lower().strip()
    if normalized_provider not in _DEFAULT_MODELS:
        allowed = ", ".join(sorted(_DEFAULT_MODELS))
        err_console.print(
            f"Error: unsupported provider '{provider}'. Choose one of: {allowed}.",
            markup=False,
        )
        raise typer.Exit(code=2)

    chosen_model = model or _DEFAULT_MODELS[normalized_provider]

    suite_path = directory / "evals" / "sample_suite.yaml"
    prompt_path = directory / "prompts" / "system.md"
    schema_path = directory / "schemas" / "output.json"
    targets = [suite_path, prompt_path, schema_path]

    existing = [path for path in targets if path.exists()]
    if existing and not force:
        joined = ", ".join(str(p) for p in existing)
        err_console.print(
            f"Refusing to overwrite existing file(s): {joined}. Re-run with --force to replace.",
            markup=False,
        )
        raise typer.Exit(code=2)

    prompt_content = (
        "You are a concise customer support classifier.\n"
        "Respond ONLY with a valid JSON object matching the required schema.\n"
        "Do not wrap the JSON in markdown code fences.\n"
        "Allowed intents: billing_refund, technical_support, general_inquiry, flagged_abuse.\n"
    )
    schema_content = (
        "{\n"
        '  "$schema": "https://json-schema.org/draft/2020-12/schema",\n'
        '  "type": "object",\n'
        '  "required": ["intent", "summary"],\n'
        '  "properties": {\n'
        '    "intent": {\n'
        '      "type": "string",\n'
        '      "enum": ["billing_refund", "technical_support", '
        '"general_inquiry", "flagged_abuse"]\n'
        "    },\n"
        '    "summary": { "type": "string", "minLength": 1 }\n'
        "  },\n"
        '  "additionalProperties": false\n'
        "}\n"
    )
    suite_content = (
        'name: "Sample Support Triage Suite"\n'
        f'provider: "{normalized_provider}"\n'
        f'model: "{chosen_model}"\n'
        "temperature: 0.0\n"
        'system_prompt_file: "../prompts/system.md"\n'
        "\n"
        "cases:\n"
        '  - id: "refund_request"\n'
        '    input: "I was charged twice for order #1234. Please refund one charge."\n'
        "    assert:\n"
        '      - type: "json_schema"\n'
        '        schema_file: "../schemas/output.json"\n'
        '      - type: "json_path"\n'
        '        path: "$.intent"\n'
        '        equals: "billing_refund"\n'
        '      - type: "max_tokens"\n'
        "        limit: 250\n"
    )

    for path, content in (
        (prompt_path, prompt_content),
        (schema_path, schema_content),
        (suite_path, suite_content),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        out_console.print(f"Created {path}", markup=False)

    out_console.print(f"\nNext step: benchpress run {suite_path}", style="bold", markup=False)


@cache_app.command("stats")
def cache_stats_command(
    state_dir: Path = typer.Option(  # noqa: B008
        Path(".benchpress"),
        "--state-dir",
        help="Directory for Benchpress local cache and baselines.",
    ),
) -> None:
    """Display local SQLite cache size, entry count, and per-model breakdown."""
    out_console = Console()
    stats = get_cache_stats(state_dir / "cache.db")
    if not stats.exists:
        out_console.print(f"No cache database found at {stats.db_path}.", markup=False)
        out_console.print("Entries: 0 | Size: 0 B", markup=False)
        return

    out_console.print(f"Cache: {stats.db_path}", style="bold", markup=False)
    out_console.print(
        f"Entries: {stats.entry_count} | Size: {_format_bytes(stats.size_bytes)}",
        markup=False,
    )
    if stats.models:
        out_console.print("By model:", markup=False)
        for label, count in stats.models.items():
            out_console.print(f"  {label}: {count}", markup=False)


@cache_app.command("clear")
def cache_clear_command(
    state_dir: Path = typer.Option(  # noqa: B008
        Path(".benchpress"),
        "--state-dir",
        help="Directory for Benchpress local cache and baselines.",
    ),
) -> None:
    """Remove all entries from the local SQLite response cache."""
    out_console = Console()
    db_path = state_dir / "cache.db"
    removed = clear_cache(db_path)
    if not db_path.is_file():
        out_console.print(f"No cache database found at {db_path}. Nothing cleared.", markup=False)
        return
    out_console.print(f"Cleared {removed} cached response(s) from {db_path}.", markup=False)
