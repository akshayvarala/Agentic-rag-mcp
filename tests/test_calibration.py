"""Tests for dense-score threshold calibration."""

import json

import pytest

from rag.calibration import calibrate_threshold, format_calibration_summary


class ScorePipeline:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def search(self, query, top_k=10, filters=None, min_score=None):
        self.calls.append({"query": query, "min_score": min_score})
        score = self.scores[query]
        return {
            "query": query,
            "total_found": 1,
            "status": "ok",
            "abstained": False,
            "top_score": score,
            "min_score": min_score,
            "chunks": [],
        }


def _fixture(tmp_path, queries):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps({"schema_version": 2, "queries": queries}), encoding="utf-8")
    return path


def test_separable_scores_produce_midpoint_threshold(tmp_path):
    fixture = _fixture(
        tmp_path,
        [
            {"id": "a1", "query": "a1", "relevant_documents": ["x.md"]},
            {"id": "a2", "query": "a2", "relevant_documents": ["x.md"]},
            {"id": "u1", "query": "u1", "answerable": False},
            {"id": "u2", "query": "u2", "answerable": False},
        ],
    )
    pipeline = ScorePipeline({"a1": 0.8, "a2": 0.7, "u1": 0.2, "u2": 0.3})
    result = calibrate_threshold(pipeline, fixture, top_k=5)

    assert result["roc_auc"] == 1.0
    assert 0.3 < result["recommended_min_score"] < 0.7
    assert result["recommended_metrics"]["answerable_retrieval_rate"] == 1.0
    assert result["recommended_metrics"]["unanswerable_abstention_rate"] == 1.0
    assert result["recommended_metrics"]["balanced_accuracy"] == 1.0
    assert all(call["min_score"] is None for call in pipeline.calls)


def test_overlapping_scores_are_reported(tmp_path):
    fixture = _fixture(
        tmp_path,
        [
            {"id": "a1", "query": "a1", "relevant_documents": ["x.md"]},
            {"id": "a2", "query": "a2", "relevant_documents": ["x.md"]},
            {"id": "u1", "query": "u1", "answerable": False},
            {"id": "u2", "query": "u2", "answerable": False},
        ],
    )
    pipeline = ScorePipeline({"a1": 0.9, "a2": 0.3, "u1": 0.8, "u2": 0.2})
    result = calibrate_threshold(pipeline, fixture)

    assert result["roc_auc"] == 0.75
    assert result["recommended_metrics"]["balanced_accuracy"] < 1.0
    summary = format_calibration_summary(result)
    assert "Recommended min_score" in summary
    assert "ROC AUC" in summary


def test_calibration_requires_both_classes(tmp_path):
    fixture = _fixture(
        tmp_path,
        [{"id": "a1", "query": "a1", "relevant_documents": ["x.md"]}],
    )
    with pytest.raises(ValueError, match="both answerable and unanswerable"):
        calibrate_threshold(ScorePipeline({"a1": 0.8}), fixture)
