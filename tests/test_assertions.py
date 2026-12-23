"""Unit tests for all 7 Phase 1 built-in deterministic assertions."""

from __future__ import annotations

import json
from pathlib import Path

from benchpress.assertions import evaluate_assertion
from benchpress.schema import AssertionSpec, ProviderResponse


def _resp(text: str, total_tokens: int = 100, latency_ms: float = 250.0) -> ProviderResponse:
    return ProviderResponse(text=text, total_tokens=total_tokens, latency_ms=latency_ms)


def test_json_schema_inline_and_strict_fences(tmp_path: Path) -> None:
    schema = {
        "type": "object",
        "required": ["intent"],
        "properties": {"intent": {"type": "string"}},
        "additionalProperties": False,
    }
    valid = _resp('{"intent": "billing_refund"}')
    fenced = _resp('```json\n{"intent": "billing_refund"}\n```')
    invalid = _resp('{"intent": 123}')

    spec_strict = AssertionSpec(type="json_schema", schema=schema)
    assert evaluate_assertion(spec_strict, valid, tmp_path).passed is True
    assert evaluate_assertion(spec_strict, fenced, tmp_path).passed is False
    bad_res = evaluate_assertion(spec_strict, invalid, tmp_path)
    assert bad_res.passed is False
    assert "$.intent" in bad_res.message

    spec_fences = AssertionSpec(
        type="json_schema", schema=schema, strip_markdown_fences=True
    )
    assert evaluate_assertion(spec_fences, fenced, tmp_path).passed is True


def test_json_schema_file(tmp_path: Path) -> None:
    schema_file = tmp_path / "schema.json"
    schema_file.write_text(
        json.dumps(
            {
                "type": "object",
                "required": ["ok"],
                "properties": {"ok": {"type": "boolean"}},
            }
        ),
        encoding="utf-8",
    )
    spec = AssertionSpec(type="json_schema", schema_file="schema.json")
    assert evaluate_assertion(spec, _resp('{"ok": true}'), tmp_path).passed is True
    assert evaluate_assertion(spec, _resp("{}"), tmp_path).passed is False


def test_json_path_comparators(tmp_path: Path) -> None:
    payload = _resp(
        '{"intent": "general_inquiry", '
        '"meta": {"flag": false, "note": "Order #9921"}, '
        '"empty": null}'
    )

    assert evaluate_assertion(
        AssertionSpec(type="json_path", path="$.intent", equals="general_inquiry"),
        payload,
        tmp_path,
    ).passed is True

    miss = evaluate_assertion(
        AssertionSpec(type="json_path", path="$.intent", equals="flagged_abuse"),
        payload,
        tmp_path,
    )
    assert miss.passed is False
    assert miss.target == "$.intent"
    assert miss.expected == "flagged_abuse"
    assert miss.actual == "general_inquiry"

    assert evaluate_assertion(
        AssertionSpec(type="json_path", path="$.meta.flag", equals=False),
        payload,
        tmp_path,
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="json_path", path="$.empty", equals=None),
        payload,
        tmp_path,
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="json_path", path="$.nonexistent", exists=False),
        payload,
        tmp_path,
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="json_path", path="$.nonexistent", exists=True),
        payload,
        tmp_path,
    ).passed is False
    assert evaluate_assertion(
        AssertionSpec(type="json_path", path="$.meta.note", contains="9921"),
        payload,
        tmp_path,
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="json_path", path="$.meta.note", regex=r"#\d{4}$"),
        payload,
        tmp_path,
    ).passed is True


def test_regex_assertion(tmp_path: Path) -> None:
    resp = _resp("Order ID: #9921 confirmed")
    assert evaluate_assertion(
        AssertionSpec(type="regex", pattern=r"order id: #\d+", flags=["i"]),
        resp,
        tmp_path,
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="regex", pattern=r"order id: #\d+"),
        resp,
        tmp_path,
    ).passed is False


def test_contains_and_not_contains(tmp_path: Path) -> None:
    resp = _resp("As an AI language model, I cannot refund that.")
    assert evaluate_assertion(
        AssertionSpec(type="contains", value="AI language model"),
        resp,
        tmp_path,
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="contains", value="ai language model", case_sensitive=False),
        resp,
        tmp_path,
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="contains", value="ai language model", case_sensitive=True),
        resp,
        tmp_path,
    ).passed is False
    assert evaluate_assertion(
        AssertionSpec(type="not_contains", value="AI language model"),
        resp,
        tmp_path,
    ).passed is False
    assert evaluate_assertion(
        AssertionSpec(type="not_contains", value="refund approved"),
        resp,
        tmp_path,
    ).passed is True


def test_max_tokens_and_max_latency_boundaries(tmp_path: Path) -> None:
    resp = _resp("ok", total_tokens=250, latency_ms=1500.0)
    assert evaluate_assertion(
        AssertionSpec(type="max_tokens", limit=250), resp, tmp_path
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="max_tokens", limit=249), resp, tmp_path
    ).passed is False
    assert evaluate_assertion(
        AssertionSpec(type="max_latency_ms", limit=1500), resp, tmp_path
    ).passed is True
    assert evaluate_assertion(
        AssertionSpec(type="max_latency_ms", limit=1499), resp, tmp_path
    ).passed is False
