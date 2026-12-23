"""Pydantic v2 schemas defining Benchpress suites, requests, responses, and results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

AssertionType = Literal[
    "json_schema",
    "json_path",
    "regex",
    "contains",
    "not_contains",
    "max_tokens",
    "max_latency_ms",
    "max_cost_usd",
    "tool_called",
    "llm_judge",
    "python",
]


class ToolCall(BaseModel):
    """Normalized tool/function call emitted by a model provider."""

    id: str | None = None
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ProviderRequest(BaseModel):
    """Provider-agnostic LLM completion request."""

    provider: str
    model: str
    temperature: float = 0.0
    system_prompt: str = ""
    user_input: str | list[dict[str, Any]]
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = 60.0


class ProviderResponse(BaseModel):
    """Normalized LLM completion response."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float | None = None
    cached: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)


class AssertionSpec(BaseModel):
    """Single deterministic assertion configured on a test case."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    type: AssertionType
    json_schema_obj: dict[str, Any] | None = Field(default=None, alias="schema")
    schema_file: str | None = None
    path: str | None = None
    equals: Any = None
    contains: str | None = None
    not_contains: str | None = None
    exists: bool | None = None
    regex: str | None = None
    value: str | None = None
    pattern: str | None = None
    flags: list[str] = Field(default_factory=list)
    case_sensitive: bool = True
    limit: float | None = None
    strip_markdown_fences: bool = False
    name: str | None = None
    called: bool = True
    arguments: dict[str, Any] | None = None
    arguments_subset: dict[str, Any] | None = None
    min_calls: int | None = None
    max_calls: int | None = None
    rubric: str | None = None
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float | None = None
    file: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_by_type(self) -> AssertionSpec:
        if self.type == "json_schema":
            if self.json_schema_obj is None and not self.schema_file:
                raise ValueError("json_schema assertion requires either 'schema' or 'schema_file'.")
            if self.json_schema_obj is not None and self.schema_file:
                raise ValueError(
                    "json_schema assertion accepts only one of 'schema' or 'schema_file'."
                )
        elif self.type == "json_path":
            if not self.path:
                raise ValueError("json_path assertion requires 'path'.")
            comparators = {"equals", "contains", "not_contains", "exists", "regex"}
            if not (self.model_fields_set & comparators):
                raise ValueError(
                    "json_path assertion requires at least one of: "
                    "equals, contains, not_contains, exists, regex."
                )
        elif self.type == "regex":
            if self.pattern is None:
                raise ValueError("regex assertion requires 'pattern'.")
        elif self.type in {"contains", "not_contains"}:
            if self.value is None:
                raise ValueError(f"{self.type} assertion requires 'value'.")
        elif self.type in {"max_tokens", "max_latency_ms", "max_cost_usd"}:
            if self.limit is None:
                raise ValueError(f"{self.type} assertion requires 'limit'.")
            if self.limit < 0:
                raise ValueError(f"{self.type} assertion 'limit' must be >= 0.")
        elif self.type == "tool_called":
            if not self.name or not self.name.strip():
                raise ValueError("tool_called assertion requires a non-empty 'name'.")
            if not self.called and self.min_calls is not None and self.min_calls > 0:
                raise ValueError(
                    "tool_called assertion cannot require min_calls > 0 when called=False."
                )
            if self.min_calls is not None and self.min_calls < 0:
                raise ValueError("tool_called assertion 'min_calls' must be >= 0.")
            if self.max_calls is not None and self.max_calls < 0:
                raise ValueError("tool_called assertion 'max_calls' must be >= 0.")
            if (
                self.min_calls is not None
                and self.max_calls is not None
                and self.min_calls > self.max_calls
            ):
                raise ValueError(
                    "tool_called assertion requires 'min_calls' <= 'max_calls'."
                )
        elif self.type == "llm_judge" and (not self.rubric or not self.rubric.strip()):
            raise ValueError("llm_judge assertion requires a non-empty 'rubric'.")
        elif self.type == "python":
            if not self.file or ":" not in self.file:
                raise ValueError(
                    "python assertion requires 'file' in 'path/to/checks.py:func_name' format."
                )
            rel_file, func_name = self.file.rsplit(":", 1)
            if not rel_file.strip() or not func_name.strip():
                raise ValueError(
                    "python assertion requires both a file path and function name "
                    "in 'file' ('path/to/checks.py:func_name')."
                )
        return self


class TestCaseSpec(BaseModel):
    """Single prompt regression test case inside a suite."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str
    input: str | list[dict[str, Any]]
    assertions: list[AssertionSpec] = Field(default_factory=list, alias="assert")
    temperature: float | None = None
    max_tokens: int | None = None
    system_prompt: str | None = None
    system_prompt_file: str | None = None

    @model_validator(mode="after")
    def _validate_case(self) -> TestCaseSpec:
        if not self.id.strip():
            raise ValueError("Test case 'id' must be non-empty.")
        if self.system_prompt is not None and self.system_prompt_file is not None:
            raise ValueError(
                f"Case '{self.id}': specify only one of 'system_prompt' or 'system_prompt_file'."
            )
        return self


class ModelTarget(BaseModel):
    """Single provider/model target for matrix suite execution."""

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    label: str | None = None


class SuiteSpec(BaseModel):
    """Top-level suite configuration parsed from YAML or TOML."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    name: str
    provider: str | None = None
    model: str | None = None
    models: list[ModelTarget] | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = 60.0
    system_prompt: str | None = None
    system_prompt_file: str | None = None
    tools: list[dict[str, Any]] | None = None
    tools_file: str | None = None
    cases: list[TestCaseSpec]

    @model_validator(mode="after")
    def _validate_suite(self) -> SuiteSpec:
        if self.models is not None:
            if not self.models:
                raise ValueError("Suite 'models' matrix must contain at least one target.")
            for target in self.models:
                if not target.model.strip():
                    raise ValueError("Each matrix target in 'models' requires a non-empty 'model'.")
                resolved_provider = target.provider or self.provider
                if not resolved_provider or not resolved_provider.strip():
                    raise ValueError(
                        f"Matrix target '{target.model}' requires a 'provider' "
                        "(on the target or at suite level)."
                    )
        else:
            if not self.provider or not self.provider.strip():
                raise ValueError("Suite requires 'provider' (or a non-empty 'models' list).")
            if not self.model or not self.model.strip():
                raise ValueError("Suite requires 'model' (or a non-empty 'models' list).")

        if not self.cases:
            raise ValueError("Suite must define at least one test case in 'cases'.")
        if self.system_prompt is not None and self.system_prompt_file is not None:
            raise ValueError("Specify only one of 'system_prompt' or 'system_prompt_file'.")
        if self.tools is not None and self.tools_file is not None:
            raise ValueError("Specify only one of 'tools' or 'tools_file'.")
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Duplicate test case id '{case.id}' in suite '{self.name}'.")
            seen.add(case.id)
        return self

    def resolved_targets(self) -> list[ModelTarget]:
        """Return normalized provider/model targets from matrix config or single-model fields."""
        if self.models is not None:
            targets: list[ModelTarget] = []
            for target in self.models:
                provider = target.provider or self.provider or ""
                targets.append(
                    ModelTarget(
                        provider=provider,
                        model=target.model,
                        temperature=(
                            target.temperature
                            if target.temperature is not None
                            else self.temperature
                        ),
                        max_tokens=(
                            target.max_tokens
                            if target.max_tokens is not None
                            else self.max_tokens
                        ),
                        base_url=target.base_url if target.base_url is not None else self.base_url,
                        api_key_env=(
                            target.api_key_env
                            if target.api_key_env is not None
                            else self.api_key_env
                        ),
                        label=target.label or f"{provider}/{target.model}",
                    )
                )
            return targets

        provider = self.provider or ""
        model = self.model or ""
        return [
            ModelTarget(
                provider=provider,
                model=model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                base_url=self.base_url,
                api_key_env=self.api_key_env,
                label=f"{provider}/{model}",
            )
        ]


class LoadedSuite(BaseModel):
    """Suite specification paired with resolved file paths and prompt/tool contents."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spec: SuiteSpec
    source_path: Path
    suite_dir: Path
    resolved_system_prompt: str = ""
    resolved_case_prompts: dict[str, str] = Field(default_factory=dict)
    resolved_tools: list[dict[str, Any]] | None = None


class AssertionResult(BaseModel):
    """Evaluation outcome of a single assertion."""

    assertion_type: str
    passed: bool
    message: str
    expected: Any = None
    actual: Any = None
    target: str | None = None


class CaseBaselineDelta(BaseModel):
    """Delta comparing a case result against its saved golden baseline."""

    token_delta: int | None = None
    latency_delta_ms: float | None = None
    output_changed: bool = False
    regression: bool = False
    diff_text: str | None = None


class CaseResult(BaseModel):
    """Execution outcome of a single test case."""

    case_id: str
    passed: bool
    response: ProviderResponse | None = None
    assertions: list[AssertionResult] = Field(default_factory=list)
    error: str | None = None
    cache_key: str | None = None
    baseline_delta: CaseBaselineDelta | None = None


class SuiteResult(BaseModel):
    """Aggregated outcome for an entire test suite run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    suite_name: str
    provider: str
    model: str
    source_path: Path
    cases: list[CaseResult]

    @property
    def passed_count(self) -> int:
        return sum(1 for case in self.cases if case.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for case in self.cases if not case.passed)

    @property
    def total_tokens(self) -> int:
        return sum(case.response.total_tokens for case in self.cases if case.response is not None)

    @property
    def total_cost_usd(self) -> float | None:
        costs = [
            case.response.estimated_cost_usd
            for case in self.cases
            if case.response is not None and case.response.estimated_cost_usd is not None
        ]
        if not costs:
            return None
        return sum(costs)

    @property
    def cache_hits(self) -> int:
        return sum(
            1 for case in self.cases if case.response is not None and case.response.cached
        )

    @property
    def all_passed(self) -> bool:
        return all(case.passed for case in self.cases)

    @property
    def pass_rate(self) -> float:
        if not self.cases:
            return 0.0
        return self.passed_count / len(self.cases)

    @property
    def avg_latency_ms(self) -> float:
        latencies = [
            case.response.latency_ms
            for case in self.cases
            if case.response is not None
        ]
        if not latencies:
            return 0.0
        return sum(latencies) / len(latencies)
