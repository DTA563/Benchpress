"""Typer CLI entry point for Benchpress."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console

from benchpress import __version__
from benchpress.loader import SuiteLoadError, discover_suite_files, load_suite
from benchpress.providers.base import ProviderError
from benchpress.reporters.terminal import render_suite_result
from benchpress.runner import RunOptions, run_suite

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
    for index, loaded in enumerate(loaded_suites):
        if index > 0:
            out_console.print()
        try:
            result = asyncio.run(run_suite(loaded, options))
        except ProviderError as exc:
            err_console.print(f"Provider error: {exc}", markup=False)
            raise typer.Exit(code=2) from exc

        render_suite_result(result, console=out_console)
        if not result.all_passed:
            any_failed = True

    raise typer.Exit(code=1 if any_failed else 0)
