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
from benchpress.loader import SuiteLoadError, discover_suite_files, load_suite
from benchpress.providers.base import ProviderError
from benchpress.reporters.github import write_github_summary
from benchpress.reporters.terminal import render_matrix_comparison, render_suite_result
from benchpress.runner import RunOptions, run_suite, run_suite_matrix
from benchpress.schema import SuiteResult

app = typer.Typer(
    name="benchpress",
    help="Local-first regression runner for AI prompts, system instructions, and tool schemas.",
    no_args_is_help=True,
)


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
) -> None:
    """Run one or more prompt regression test suites."""
    err_console = Console(stderr=True)
    out_console = Console()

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
        if index > 0:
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
            if sub_index > 0:
                out_console.print()
            model_suffix = f"{result.provider}_{result.model}" if is_matrix else None

            if diff:
                baseline = load_baseline(state_dir, result, model_suffix=model_suffix)
                if baseline is not None:
                    result = apply_baseline_diff(result, baseline)
                else:
                    expected_path = baseline_path_for(
                        state_dir, result, model_suffix=model_suffix
                    )
                    out_console.print(
                        f"No baseline found at {expected_path}; skipping diff.",
                        style="dim",
                        markup=False,
                    )

            render_suite_result(result, console=out_console, show_diff=diff)

            if update_baseline:
                saved_path = save_baseline(state_dir, result, model_suffix=model_suffix)
                out_console.print(
                    f"Saved baseline: {saved_path}",
                    style="dim",
                    markup=False,
                )

            all_results.append(result)
            if not result.all_passed:
                any_failed = True

        if is_matrix:
            render_matrix_comparison(suite_results, console=out_console)

    if github_summary is not None:
        env_summary = os.getenv("GITHUB_STEP_SUMMARY")
        should_append = bool(
            env_summary and github_summary.resolve() == Path(env_summary).resolve()
        )
        write_github_summary(all_results, github_summary, append=should_append)

    raise typer.Exit(code=1 if any_failed else 0)
