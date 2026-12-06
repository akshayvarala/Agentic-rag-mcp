"""Tests for harness trace and annotated answer evaluation."""

import json

import pytest

from rag.agent_evaluation import evaluate_agent_trace, load_agent_trace


def _case(**overrides):
    case = {
        "query": "What is the return window?",
        "expected_tool_use": True,
        "tool_called": True,
        "retrieved_contexts": ["Returns are accepted within 30 days."],
        "answer": "The return window is 30 days.",
        "reference_answer": "Items can be returned within 30 days.",
        "answer_correct": True,
        "claims": [{"text": "Returns are accepted within 30 days.", "supported_by_context": True}],
    }
    case.update(overrides)
    return case


def test_tool_confusion_and_claim_details(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps(
            {
                "cases": [
                    _case(
                        id="tp",
                        claims=[
                            {"text": "Returns are accepted within 30 days.", "supported_by_context": True},
                            {"text": "Returns include free shipping.", "supported_by_context": False},
                        ],
                    ),
                    _case(
                        id="fp",
                        query="What is 2 + 2?",
                        expected_tool_use=False,
                        answer="4",
                        reference_answer="4",
                        claims=[{"text": "2 + 2 equals 4.", "supported_by_context": True}],
                    ),
                    _case(
                        id="fn",
                        query="What is the warranty period?",
                        tool_called=False,
                        answer="One year.",
                        reference_answer="Two years.",
                        answer_correct=False,
                        claims=[],
                    ),
                    _case(
                        id="tn",
                        query="Name a primary color.",
                        expected_tool_use=False,
                        tool_called=False,
                        answer="Red.",
                        reference_answer="Red.",
                        claims=[],
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )

    result = evaluate_agent_trace(trace)

    assert result["tool_use"]["true_positive"] == 1
    assert result["tool_use"]["false_positive"] == 1
    assert result["tool_use"]["false_negative"] == 1
    assert result["tool_use"]["true_negative"] == 1
    assert result["tool_use"]["precision"] == 0.5
    assert result["tool_use"]["recall"] == 0.5
    assert result["tool_use"]["f1"] == 0.5
    assert result["tool_use"]["false_positive_cases"][0]["case_id"] == "fp"
    assert result["tool_use"]["false_negative_cases"][0]["case_id"] == "fn"

    assert result["answer_grounding"]["annotated_claims"] == 3
    assert result["answer_grounding"]["supported_claims"] == 2
    assert result["answer_grounding"]["faithfulness"] == pytest.approx(2 / 3)
    assert result["answer_grounding"]["unsupported_claim_details"][0]["case_id"] == "tp"
    assert result["answer_grounding"]["unsupported_claim_details"][0]["claim"] == (
        "Returns include free shipping."
    )

    assert result["answer_correctness"]["annotated_answers"] == 4
    assert result["answer_correctness"]["accuracy"] == 0.75
    assert result["answer_correctness"]["incorrect_cases"][0]["case_id"] == "fn"
    assert result["per_case"][0]["case_id"] == "tp"


def test_missing_required_field_rejected(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"cases": [{"query": "q"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'expected_tool_use'"):
        load_agent_trace(trace)


def test_claim_label_must_be_boolean(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps({"cases": [_case(claims=[{"text": "x", "supported_by_context": "yes"}])]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="boolean supported_by_context"):
        load_agent_trace(trace)


def test_no_claims_returns_null_grounding(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"cases": [_case(claims=[])]}), encoding="utf-8")
    result = evaluate_agent_trace(trace)
    assert result["answer_grounding"]["faithfulness"] is None
    assert result["answer_grounding"]["unsupported_claim_rate"] is None
