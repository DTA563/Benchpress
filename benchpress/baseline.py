"""Deterministic golden baseline persistence and regression diffing."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from benchpress.schema import CaseBaselineDelta, CaseResult, SuiteResult, ToolCall

_INVALID_SLUG_CHARS = re.compile(r"[^a-z0-9_-]+")


def _slugify(value: str) -> str:
    return _INVALID_SLUG_CHARS.sub("-", value.lower()).strip("-_")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _serialize_tool_calls(tool_calls: list[ToolCall]) -> list[dict[str, Any]]:
    return [tc.model_dump(mode="json") for tc in tool_calls]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)


def _build_unified_diff(case_id: str, old_text: str, new_text: str) -> str:
    fromfile = f"baseline/{case_id}"
    tofile = f"current/{case_id}"
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=fromfile,
            tofile=tofile,
            lineterm="",
        )
    )
    if not lines and old_text != new_text:
        lines = list(
            difflib.unified_diff(
                [repr(old_text)],
                [repr(new_text)],
                fromfile=fromfile,
                tofile=tofile,
                lineterm="",
            )
        )
    return "\n".join(lines)


def suite_slug(source_path: Path, suite_name: str) -> str:
    """Return a lowercase filesystem-safe slug ([a-z0-9_-]) for a suite."""
    slug = _slugify(Path(source_path).stem)
    if slug:
        return slug
    fallback = _slugify(suite_name)
    return fallback or "suite"


def baseline_path_for(
    state_dir: Path,
    result: SuiteResult,
    *,
    model_suffix: str | None = None,
) -> Path:
    """Return the canonical baseline JSON path for a suite result."""
    slug = suite_slug(result.source_path, result.suite_name)
    if model_suffix:
        suffix = _slugify(model_suffix)
        if suffix:
            slug = f"{slug}__{suffix}"
    return Path(state_dir) / "baselines" / f"{slug}.json"


class BaselineCaseEntry(BaseModel):
    """Snapshot of a single test case stored inside a baseline file."""

    case_id: str
    passed: bool
    output_sha256: str
    output_text: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    total_tokens: int
    latency_ms: float


class BaselineFile(BaseModel):
    """Top-level golden baseline document written as deterministic JSON."""

    version: int = 1
    suite_name: str
    provider: str
    model: str
    cases: dict[str, BaselineCaseEntry] = Field(default_factory=dict)


def _case_to_entry(case: CaseResult) -> BaselineCaseEntry:
    if case.response is not None:
        output_text = case.response.text
        tool_calls = _serialize_tool_calls(case.response.tool_calls)
        total_tokens = case.response.total_tokens
        latency_ms = case.response.latency_ms
    else:
        output_text = ""
        tool_calls = []
        total_tokens = 0
        latency_ms = 0.0

    return BaselineCaseEntry(
        case_id=case.case_id,
        passed=case.passed,
        output_sha256=_sha256_text(output_text),
        output_text=output_text,
        tool_calls=tool_calls,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
    )


def save_baseline(
    state_dir: Path,
    result: SuiteResult,
    *,
    model_suffix: str | None = None,
) -> Path:
    """Write a suite result as a deterministic, Git-clean baseline JSON file."""
    path = baseline_path_for(state_dir, result, model_suffix=model_suffix)
    path.parent.mkdir(parents=True, exist_ok=True)

    sorted_cases = sorted(result.cases, key=lambda c: c.case_id)
    baseline = BaselineFile(
        suite_name=result.suite_name,
        provider=result.provider,
        model=result.model,
        cases={case.case_id: _case_to_entry(case) for case in sorted_cases},
    )
    payload = json.dumps(
        baseline.model_dump(mode="json"),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
    )
    path.write_text(f"{payload}\n", encoding="utf-8", newline="\n")
    return path


def load_baseline(
    state_dir: Path,
    result: SuiteResult,
    *,
    model_suffix: str | None = None,
) -> BaselineFile | None:
    """Load the saved baseline file for a suite result, or return None if missing."""
    path = baseline_path_for(state_dir, result, model_suffix=model_suffix)
    if not path.exists():
        return None
    return BaselineFile.model_validate_json(path.read_text(encoding="utf-8"))


def apply_baseline_diff(result: SuiteResult, baseline: BaselineFile) -> SuiteResult:
    """Return a new SuiteResult with CaseBaselineDelta populated for matching cases."""
    updated_cases: list[CaseResult] = []
    for case in result.cases:
        base = baseline.cases.get(case.case_id)
        if base is None:
            updated_cases.append(case.model_copy(update={"baseline_delta": None}))
            continue

        regression = base.passed and not case.passed
        if case.response is not None:
            token_delta: int | None = case.response.total_tokens - base.total_tokens
            latency_delta_ms: float | None = case.response.latency_ms - base.latency_ms
            current_text = case.response.text
            current_sha = _sha256_text(current_text)
            current_tool_calls = _serialize_tool_calls(case.response.tool_calls)
            text_changed = current_sha != base.output_sha256
            tools_changed = current_tool_calls != base.tool_calls
            output_changed = text_changed or tools_changed

            diff_text: str | None = None
            if text_changed:
                diff_text = _build_unified_diff(case.case_id, base.output_text, current_text)
            elif tools_changed:
                diff_text = _build_unified_diff(
                    case.case_id,
                    _canonical_json(base.tool_calls),
                    _canonical_json(current_tool_calls),
                )
        else:
            token_delta = None
            latency_delta_ms = None
            output_changed = False
            diff_text = None

        delta = CaseBaselineDelta(
            token_delta=token_delta,
            latency_delta_ms=latency_delta_ms,
            output_changed=output_changed,
            regression=regression,
            diff_text=diff_text,
        )
        updated_cases.append(case.model_copy(update={"baseline_delta": delta}))

    return result.model_copy(update={"cases": updated_cases})
