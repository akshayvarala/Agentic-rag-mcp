"""Evaluation of harness MCP decisions and answer grounding from annotated traces.

This module intentionally does not generate answers or call an LLM judge. A trace
must contain human-reviewed labels for tool necessity, correctness, and whether each
answer claim is supported by the retrieved context.

Trace case schema (required keys):
    query, expected_tool_use, tool_called, answer, reference_answer,
    retrieved_contexts
Optional keys:
    id, claims (list of {text, supported_by_context}), answer_correct
"""

import json
from pathlib import Path
from typing import Any


def load_agent_trace(path: Path | str) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(cases, list) or not cases:
        raise ValueError("Trace must be a non-empty JSON list or an object with a non-empty 'cases' list")

    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"Trace case #{index} must be an object")
        for key in ("query", "expected_tool_use", "tool_called"):
            if key not in case:
                raise ValueError(f"Trace case #{index} is missing '{key}'")
        if not isinstance(case["expected_tool_use"], bool) or not isinstance(case["tool_called"], bool):
            raise ValueError(f"Trace case #{index} expected_tool_use and tool_called must be booleans")
        if not isinstance(case.get("answer"), str):
            raise ValueError(f"Trace case #{index} answer must be a string")
        if not isinstance(case.get("reference_answer"), str):
            raise ValueError(f"Trace case #{index} reference_answer must be a string")
        if not isinstance(case.get("retrieved_contexts"), list) or not all(
            isinstance(context, str) for context in case["retrieved_contexts"]
        ):
            raise ValueError(f"Trace case #{index} retrieved_contexts must be a list of strings")
        if "answer_correct" in case and not isinstance(case["answer_correct"], bool):
            raise ValueError(f"Trace case #{index} answer_correct must be a boolean when provided")
        if "claims" in case:
            if not isinstance(case["claims"], list):
                raise ValueError(f"Trace case #{index} claims must be a list")
            for claim_index, claim in enumerate(case["claims"]):
                if (
                    not isinstance(claim, dict)
                    or not isinstance(claim.get("text"), str)
                    or not isinstance(claim.get("supported_by_context"), bool)
                ):
                    raise ValueError(
                        f"Trace case #{index} claim #{claim_index} needs text and a boolean supported_by_context label"
                    )
    return cases


def _case_id(case: dict[str, Any], index: int) -> str:
    return str(case.get("id") or f"case-{index + 1}")


def evaluate_agent_trace(trace_path: Path | str) -> dict[str, Any]:
    """Compute tool-choice and human-annotated answer-grounding metrics."""
    cases = load_agent_trace(trace_path)
    tp = sum(c["expected_tool_use"] and c["tool_called"] for c in cases)
    fp = sum(not c["expected_tool_use"] and c["tool_called"] for c in cases)
    fn = sum(c["expected_tool_use"] and not c["tool_called"] for c in cases)
    tn = sum(not c["expected_tool_use"] and not c["tool_called"] for c in cases)

    tool_precision = tp / (tp + fp) if tp + fp else 0.0
    tool_recall = tp / (tp + fn) if tp + fn else 0.0
    tool_f1 = (
        2 * tool_precision * tool_recall / (tool_precision + tool_recall)
        if tool_precision + tool_recall
        else 0.0
    )

    false_positives = []
    false_negatives = []
    per_case = []
    unsupported_claims = []
    supported_claims = 0
    claim_count = 0
    cases_with_claims = 0

    for index, case in enumerate(cases):
        case_supported = 0
        case_unsupported = 0
        if case["tool_called"]:
            for claim in case.get("claims", []):
                claim_count += 1
                if claim["supported_by_context"]:
                    supported_claims += 1
                    case_supported += 1
                else:
                    case_unsupported += 1
                    unsupported_claims.append(
                        {
                            "case_index": index,
                            "case_id": _case_id(case, index),
                            "query": case["query"],
                            "claim": claim["text"],
                        }
                    )
            if case.get("claims"):
                cases_with_claims += 1

        if not case["expected_tool_use"] and case["tool_called"]:
            false_positives.append(
                {
                    "case_index": index,
                    "case_id": _case_id(case, index),
                    "query": case["query"],
                    "answer": case["answer"],
                }
            )
        if case["expected_tool_use"] and not case["tool_called"]:
            false_negatives.append(
                {
                    "case_index": index,
                    "case_id": _case_id(case, index),
                    "query": case["query"],
                    "answer": case["answer"],
                }
            )

        per_case.append(
            {
                "case_index": index,
                "case_id": _case_id(case, index),
                "query": case["query"],
                "expected_tool_use": case["expected_tool_use"],
                "tool_called": case["tool_called"],
                "tool_decision_correct": case["expected_tool_use"] == case["tool_called"],
                "claims_supported": case_supported,
                "claims_unsupported": case_unsupported,
                "answer_correct": case.get("answer_correct"),
            }
        )

    correctness_labels = [case["answer_correct"] for case in cases if isinstance(case.get("answer_correct"), bool)]
    incorrect_cases = [
        {
            "case_index": index,
            "case_id": _case_id(case, index),
            "query": case["query"],
            "answer": case["answer"],
            "reference_answer": case["reference_answer"],
        }
        for index, case in enumerate(cases)
        if case.get("answer_correct") is False
    ]

    unsupported = claim_count - supported_claims
    return {
        "cases_evaluated": len(cases),
        "tool_use": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "accuracy": (tp + tn) / len(cases),
            "precision": tool_precision,
            "recall": tool_recall,
            "f1": tool_f1,
            "false_positive_cases": false_positives,
            "false_negative_cases": false_negatives,
        },
        "answer_grounding": {
            "annotated_claims": claim_count,
            "cases_with_claims": cases_with_claims,
            "supported_claims": supported_claims,
            "unsupported_claims": unsupported,
            "faithfulness": supported_claims / claim_count if claim_count else None,
            "unsupported_claim_rate": unsupported / claim_count if claim_count else None,
            "unsupported_claim_details": unsupported_claims,
        },
        "answer_correctness": {
            "annotated_answers": len(correctness_labels),
            "accuracy": sum(correctness_labels) / len(correctness_labels) if correctness_labels else None,
            "incorrect_cases": incorrect_cases,
        },
        "per_case": per_case,
    }
