"""Tests for multi-configuration retrieval comparison and reporting."""

import json

import pytest

from rag.benchmark import compare_rerankers, render_markdown
from rag.retrieval.reranker import KeywordOverlapReranker


class FakePipeline:
    def __init__(self, responses):
        self.responses = responses
        self._reranker = None
        self._candidate_multiplier = 3

    @property
    def reranker(self):
        return self._reranker

    @property
    def candidate_multiplier(self):
        return self._candidate_multiplier

    def set_reranker(self, reranker):
        self._reranker = reranker

    def set_candidate_multiplier(self, multiplier):
        self._candidate_multiplier = multiplier

    def search(self, query, top_k=10, filters=None, min_score=None):
        response = dict(self.responses[query])
        response["chunks"] = response["chunks"][:top_k]
        response["min_score"] = min_score
        return response

    def status(self):
        return {
            "embedding_model": {"model_name": "mock", "dimension": 3},
            "collection": {"points_count": 3},
            "chunk_size": 100,
            "chunk_overlap": 10,
        }


def _chunk(document, start, end, chunk_id, score):
    return {
        "id": chunk_id,
        "text": "supporting text for the query",
        "score": score,
        "rank": 0,
        "metadata": {
            "source_document": document,
            "chunk_index": 0,
            "start_char": start,
            "end_char": end,
        },
    }


def _response(query, chunks):
    return {
        "query": query,
        "total_found": len(chunks),
        "status": "ok",
        "abstained": False,
        "top_score": max((chunk["score"] for chunk in chunks), default=None),
        "min_score": None,
        "chunks": chunks,
    }


def _fixture(tmp_path):
    path = tmp_path / "fixture.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "queries": [
                    {
                        "id": "q1",
                        "query": "q1",
                        "relevant_documents": ["doc.md"],
                        "relevant_passages": [
                            {"document": "doc.md", "start_char": 0, "end_char": 50, "why": "answer"}
                        ],
                    },
                    {"id": "u1", "query": "u1", "answerable": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_compare_runs_configurations_and_restores_pipeline(tmp_path):
    fixture = _fixture(tmp_path)
    pipeline = FakePipeline(
        {
            "q1": _response(
                "q1",
                [
                    _chunk("other.md", 0, 50, "1", 0.9),
                    _chunk("doc.md", 0, 50, "2", 0.8),
                ],
            ),
            "u1": _response("u1", [_chunk("other.md", 0, 50, "3", 0.9)]),
        }
    )
    original = KeywordOverlapReranker()
    pipeline.set_reranker(original)
    pipeline.set_candidate_multiplier(4)

    result = compare_rerankers(
        pipeline,
        fixture,
        top_k=2,
        rerankers=["dense", "keyword"],
    )

    assert set(result["results"]) == {"dense", "keyword"}
    assert result["results"]["dense"]["document_metrics"]["recall_at_k"] == 1.0
    assert result["results"]["keyword"]["delta_vs_dense"]["document_recall_at_k"] == 0.0
    assert result["results"]["dense"]["latency_ms"]["mean_ms"] is not None
    assert result["results"]["dense"]["memory"]["rss_delta_mb"] is not None or (
        result["results"]["dense"]["memory"]["before"]["rss_mb"] is None
    )
    assert set(result["best_by"]) == {
        "passage_recall",
        "passage_ndcg",
        "document_ndcg",
        "abstention_accuracy",
    }
    assert result["best_by"]["abstention_accuracy"] == "dense"
    assert pipeline.reranker is original
    assert pipeline.candidate_multiplier == 4


def test_compare_reports_effective_candidate_multiplier_and_restores_original(tmp_path):
    fixture = _fixture(tmp_path)
    pipeline = FakePipeline(
        {
            "q1": _response("q1", [_chunk("doc.md", 0, 50, "1", 0.9)]),
            "u1": _response("u1", [_chunk("other.md", 0, 50, "2", 0.9)]),
        }
    )
    pipeline.set_candidate_multiplier(4)

    result = compare_rerankers(
        pipeline,
        fixture,
        top_k=1,
        rerankers=["dense"],
        candidate_multiplier=2,
    )

    assert result["candidate_multiplier"] == 2
    assert pipeline.candidate_multiplier == 4


def test_compare_rejects_empty_reranker_list(tmp_path):
    with pytest.raises(ValueError, match="At least one reranker"):
        compare_rerankers(FakePipeline({}), _fixture(tmp_path), rerankers=[])


def test_compare_report_contains_setup_results_and_failures(tmp_path):
    fixture = _fixture(tmp_path)
    pipeline = FakePipeline(
        {
            "q1": _response("q1", [_chunk("doc.md", 0, 50, "1", 0.9)]),
            "u1": _response("u1", [_chunk("other.md", 0, 50, "2", 0.8)]),
        }
    )
    result = compare_rerankers(
        pipeline,
        fixture,
        top_k=1,
        rerankers=["dense"],
    )
    report = render_markdown(result)

    assert "# Retrieval comparison" in report
    assert "| dense |" in report
    assert "Failure inspection" in report
    assert "accepted_unanswerable" in report
    assert "Passage-labeled queries: 1" in report
    assert "retrieval metrics only" in report


def test_unknown_reranker_rejected(tmp_path):
    pipeline = FakePipeline({})
    try:
        compare_rerankers(pipeline, _fixture(tmp_path), rerankers=["magic"])
    except ValueError as exc:
        assert "Unknown reranker" in str(exc)
    else:
        raise AssertionError("expected ValueError")
