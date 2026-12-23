"""Minimal zero-dependency .env loader for local Benchpress runs."""

from __future__ import annotations

import os
from pathlib import Path


def _parse_value(raw_value: str) -> str:
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    if " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return value


def load_dotenv(dotenv_path: Path | None = None) -> bool:
    """Load non-empty KEY=VALUE entries from a local .env file into os.environ.

    Existing non-empty environment variables take precedence.
    Returns True if the file existed and was read, False otherwise.
    """
    path = Path.cwd() / ".env" if dotenv_path is None else Path(dotenv_path)
    if not path.is_file():
        return False

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            continue

        key, raw_value = stripped.split("=", 1)
        key = key.strip()
        if not key:
            continue

        value = _parse_value(raw_value)
        if not value:
            continue

        if not os.environ.get(key):
            os.environ[key] = value

    return True
