"""Tests for release metric gates."""

import pytest

from rag.gates import check_gates, parse_gate, resolve_metric


def test_parse_gate():
    parsed = parse_gate("passage_metrics.recall_at_k>=0.80")
    assert parsed["path"] == "passage_metrics.recall_at_k"
    assert parsed["operator"] == ">="
    assert parsed["value"] == 0.80


@pytest.mark.parametrize("spec", ["recall", "recall=>0.8", "1recall>=0.8", "recall>=abc"])
def test_invalid_gate_rejected(spec):
    with pytest.raises(ValueError, match="Invalid gate"):
        parse_gate(spec)


def test_missing_metric_fails_closed():
    report = check_gates({"metrics": {}}, ["metrics.recall>=0.8"])
    assert report["passed"] is False
    assert report["checks"][0]["reason"] == "metric missing or non-numeric"


def test_gate_passes_and_fails():
    result = {"document_metrics": {"recall_at_k": 0.75}, "latency_ms": {"p95_ms": 120.0}}

    passing = check_gates(result, ["document_metrics.recall_at_k>=0.7", "latency_ms.p95_ms<200"])
    failing = check_gates(result, ["document_metrics.recall_at_k>=0.8", "latency_ms.p95_ms<100"])

    assert passing["passed"] is True
    assert failing["passed"] is False
    assert [check["passed"] for check in failing["checks"]] == [False, False]


def test_resolve_metric_nested_and_missing():
    assert resolve_metric({"a": {"b": 3}}, "a.b") == 3
    assert resolve_metric({"a": {"b": 3}}, "a.c") is None
    assert resolve_metric({"a": 3}, "a.b") is None
