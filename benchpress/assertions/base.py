"""Shared helpers for deterministic assertion evaluators."""

from __future__ import annotations

import json
import re
from typing import Any

_MARKDOWN_FENCE_RE = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\r?\n(.*?)\r?\n```\s*$",
    re.DOTALL,
)


def parse_json_output(
    text: str, *, strip_markdown_fences: bool = False
) -> tuple[Any | None, str | None]:
    """Parse model output as JSON.

    Strict by default so accidental markdown code fences are caught as regressions.
    Set strip_markdown_fences=True to explicitly opt into stripping surrounding fences.
    """
    candidate = text
    if strip_markdown_fences:
        match = _MARKDOWN_FENCE_RE.match(text)
        if match:
            candidate = match.group(1)

    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as exc:
        return None, f"Output is not valid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})"
