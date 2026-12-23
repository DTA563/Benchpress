"""Suite discovery, YAML/TOML parsing, and relative asset resolution."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from benchpress.schema import LoadedSuite, SuiteSpec

SUPPORTED_SUFFIXES = {".yaml", ".yml", ".toml"}


class SuiteLoadError(Exception):
    """Raised when a suite file cannot be discovered, parsed, or validated."""


def discover_suite_files(target: Path) -> list[Path]:
    """Return sorted suite files for a file path or directory."""
    if not target.exists():
        raise SuiteLoadError(f"Suite path does not exist: {target}")

    if target.is_file():
        if target.suffix.lower() not in SUPPORTED_SUFFIXES:
            allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise SuiteLoadError(
                f"Unsupported suite file format '{target.suffix}' for {target}. Expected: {allowed}"
            )
        return [target.resolve()]

    if target.is_dir():
        files = sorted(
            path.resolve()
            for path in target.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )
        if not files:
            raise SuiteLoadError(f"No YAML or TOML suite files found in directory: {target}")
        return files

    raise SuiteLoadError(f"Suite path is neither a file nor a directory: {target}")


def _parse_suite_data(path: Path) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()

    try:
        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(raw_text)
        elif suffix == ".toml":
            data = tomllib.loads(raw_text)
        else:
            raise SuiteLoadError(f"Unsupported suite extension: {suffix}")
    except (yaml.YAMLError, tomllib.TOMLDecodeError) as exc:
        raise SuiteLoadError(f"Failed to parse {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise SuiteLoadError(f"Suite file {path} must contain a top-level mapping/table.")
    return data


def _read_relative_text(suite_dir: Path, rel_path: str, label: str, suite_path: Path) -> str:
    resolved = (suite_dir / rel_path).resolve()
    if not resolved.is_file():
        raise SuiteLoadError(
            f"Suite {suite_path}: {label} not found at '{rel_path}' (resolved: {resolved})."
        )
    return resolved.read_text(encoding="utf-8")


def _read_relative_json_list(
    suite_dir: Path, rel_path: str, label: str, suite_path: Path
) -> list[dict[str, Any]]:
    raw = _read_relative_text(suite_dir, rel_path, label, suite_path)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SuiteLoadError(
            f"Suite {suite_path}: invalid JSON in {label} '{rel_path}': {exc}"
        ) from exc
    if not isinstance(parsed, list):
        raise SuiteLoadError(f"Suite {suite_path}: {label} '{rel_path}' must contain a JSON array.")
    return parsed


def load_suite(path: Path) -> LoadedSuite:
    """Parse a YAML or TOML suite file and resolve relative prompt, tool, and schema paths."""
    resolved_path = path.resolve()
    if not resolved_path.is_file():
        raise SuiteLoadError(f"Suite file does not exist: {path}")

    suite_dir = resolved_path.parent
    raw_data = _parse_suite_data(resolved_path)

    try:
        spec = SuiteSpec.model_validate(raw_data)
    except ValidationError as exc:
        raise SuiteLoadError(f"Invalid suite schema in {resolved_path}:\n{exc}") from exc

    if spec.system_prompt_file is not None:
        resolved_system_prompt = _read_relative_text(
            suite_dir, spec.system_prompt_file, "system_prompt_file", resolved_path
        )
    else:
        resolved_system_prompt = spec.system_prompt or ""

    resolved_tools: list[dict[str, Any]] | None
    if spec.tools_file is not None:
        resolved_tools = _read_relative_json_list(
            suite_dir, spec.tools_file, "tools_file", resolved_path
        )
    else:
        resolved_tools = spec.tools

    resolved_case_prompts: dict[str, str] = {}
    for case in spec.cases:
        if case.system_prompt_file is not None:
            resolved_case_prompts[case.id] = _read_relative_text(
                suite_dir,
                case.system_prompt_file,
                f"case '{case.id}' system_prompt_file",
                resolved_path,
            )
        elif case.system_prompt is not None:
            resolved_case_prompts[case.id] = case.system_prompt

        for assertion in case.assertions:
            if assertion.type == "json_schema" and assertion.schema_file is not None:
                schema_path = (suite_dir / assertion.schema_file).resolve()
                if not schema_path.is_file():
                    raise SuiteLoadError(
                        f"Suite {resolved_path}: case '{case.id}' schema_file not found at "
                        f"'{assertion.schema_file}' (resolved: {schema_path})."
                    )
            elif assertion.type == "python" and assertion.file is not None:
                rel_file, _ = assertion.file.rsplit(":", 1)
                plugin_path = (suite_dir / rel_file.strip()).resolve()
                if not plugin_path.is_file():
                    raise SuiteLoadError(
                        f"Suite {resolved_path}: case '{case.id}' python assertion file not found "
                        f"at '{rel_file}' (resolved: {plugin_path})."
                    )

    return LoadedSuite(
        spec=spec,
        source_path=resolved_path,
        suite_dir=suite_dir,
        resolved_system_prompt=resolved_system_prompt,
        resolved_case_prompts=resolved_case_prompts,
        resolved_tools=resolved_tools,
    )
