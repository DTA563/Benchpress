"""Custom Python assertion plugin loader and evaluator (v0.4)."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
from pathlib import Path
from types import ModuleType

from benchpress.schema import AssertionResult, AssertionSpec, ProviderResponse

_MODULE_CACHE: dict[tuple[Path, int], ModuleType] = {}


def _load_plugin_module(module_path: Path) -> ModuleType:
    mtime_ns = module_path.stat().st_mtime_ns
    cache_key = (module_path, mtime_ns)
    cached = _MODULE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    digest = hashlib.sha256(f"{module_path}:{mtime_ns}".encode()).hexdigest()[:12]
    module_name = f"benchpress_plugin_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module spec from '{module_path}'.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MODULE_CACHE[cache_key] = module
    return module


def _accepts_params(func: object) -> bool:
    sig = inspect.signature(func)  # type: ignore[arg-type]
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= 2


def eval_python_assertion(
    spec: AssertionSpec, response: ProviderResponse, suite_dir: Path
) -> AssertionResult:
    """Execute a user-defined Python check specified as 'path/to/checks.py:func_name'."""
    target = spec.file or ""
    if ":" not in target:
        return AssertionResult(
            assertion_type="python",
            passed=False,
            target=target,
            message="python assertion requires 'file' in 'path/to/checks.py:func_name' format.",
        )

    rel_file, func_name = target.rsplit(":", 1)
    rel_file = rel_file.strip()
    func_name = func_name.strip()
    module_path = (suite_dir / rel_file).resolve()

    if not module_path.is_file():
        return AssertionResult(
            assertion_type="python",
            passed=False,
            target=target,
            message=f"Python assertion file not found: {module_path}",
        )

    try:
        module = _load_plugin_module(module_path)
        func = getattr(module, func_name, None)
        if not callable(func):
            return AssertionResult(
                assertion_type="python",
                passed=False,
                target=target,
                message=f"Function '{func_name}' not found or not callable in '{rel_file}'.",
            )

        raw_result = func(response, spec.params) if _accepts_params(func) else func(response)
    except Exception as exc:
        return AssertionResult(
            assertion_type="python",
            passed=False,
            target=target,
            message=f"{type(exc).__name__}: {exc}",
        )

    if isinstance(raw_result, AssertionResult):
        return raw_result

    if isinstance(raw_result, bool):
        return AssertionResult(
            assertion_type="python",
            passed=raw_result,
            target=target,
            message="Custom check passed." if raw_result else "Custom check returned False.",
        )

    if (
        isinstance(raw_result, tuple)
        and len(raw_result) == 2
        and isinstance(raw_result[0], bool)
        and isinstance(raw_result[1], str)
    ):
        return AssertionResult(
            assertion_type="python",
            passed=raw_result[0],
            target=target,
            message=raw_result[1],
        )

    return AssertionResult(
        assertion_type="python",
        passed=False,
        target=target,
        message=(
            f"Unsupported return type '{type(raw_result).__name__}' from custom check. "
            "Return bool, (bool, str), or AssertionResult."
        ),
    )
