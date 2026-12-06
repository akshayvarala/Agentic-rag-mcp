"""Tests for retrieval accuracy evaluation, passage labels, and abstention."""

import json
from pathlib import Path

import pytest

from rag.evaluation import evaluate, load_fixture


def _chunk(document, start=0, end=100, chunk_id="chunk-1", score=0.9):
    return {
        "id": chunk_id,
        "text": "...",
        "score": score,
        "rank": 0,
        "metadata": {
            "source_document": document,
            "chunk_index": 0,
            "start_char": start,
            "end_char": end,
        },
    }


def _response(query, chunks, min_score=None, accepted=True, status="ok", top_score=0.9):
    return {
        "query": query,
        "total_found": len(chunks),
        "status": status,
        "abstained": not accepted,
        "top_score": top_score,
        "min_score": min_score,
        "chunks": chunks,
    }


class FakePipeline:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def search(self, query, top_k=10, filters=None, min_score=None):
        self.calls.append({"query": query, "top_k": top_k, "min_score": min_score})
        response = self.responses[query]
        response = dict(response)
        response["chunks"] = response["chunks"][:top_k]
        if "min_score" in response:
            response["min_score"] = min_score
        return response


def _write_fixture(tmp_path, queries, schema_version=2):
    path = tmp_path / "fixture.json"
    path.write_text(
        json.dumps({"schema_version": schema_version, "queries": queries}),
        encoding="utf-8",
    )
    return path


class TestLoadFixture:
    def test_list_fixture(self, tmp_path):
        f = tmp_path / "q.json"
        f.write_text(json.dumps([{"query": "a", "relevant_documents": ["x.txt"]}]))
        data = load_fixture(f)
        assert data["queries"][0]["query"] == "a"
        assert data["queries"][0]["relevant_documents"] == ["x.txt"]
        assert data["queries"][0]["answerable"] is True

    def test_dict_fixture(self, tmp_path):
        f = tmp_path / "q.json"
        f.write_text(json.dumps({"queries": [{"query": "b", "relevant_documents": ["x.txt"]}]}))
        data = load_fixture(f)
        assert data["queries"][0]["query"] == "b"

    def test_missing_query_rejected(self, tmp_path):
        f = tmp_path / "q.json"
        f.write_text(json.dumps([{"query": "a", "relevant_documents": ["x"]}, {"bad": True}]))
        with pytest.raises(ValueError, match="missing 'query'"):
            load_fixture(f)

    def test_empty_fixture_rejected(self, tmp_path):
        f = tmp_path / "q.json"
        f.write_text(json.dumps({"queries": []}))
        with pytest.raises(ValueError, match="no queries"):
            load_fixture(f)

    def test_unanswerable_query_has_no_relevance_labels(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{"id": "u1", "query": "absent", "answerable": False}],
        )
        data = load_fixture(fixture)
        assert data["queries"][0]["answerable"] is False
        assert data["queries"][0]["relevant_documents"] == []
        assert data["queries"][0]["relevant_passages"] == []

    def test_answerable_query_requires_evidence(self, tmp_path):
        fixture = _write_fixture(tmp_path, [{"query": "q", "answerable": True}])
        with pytest.raises(ValueError, match="needs relevant_documents"):
            load_fixture(fixture)

    def test_unanswerable_query_rejects_evidence(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{"query": "q", "answerable": False, "relevant_documents": ["x.md"]}],
        )
        with pytest.raises(ValueError, match="must not declare"):
            load_fixture(fixture)

    def test_passage_span_validation(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{
                "query": "q",
                "relevant_documents": ["x.md"],
                "relevant_passages": [{"document": "x.md", "start_char": 5, "end_char": 2}],
            }],
        )
        with pytest.raises(ValueError, match="invalid span"):
            load_fixture(fixture)

    def test_duplicate_ids_rejected(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [
                {"id": "a", "query": "q1", "relevant_documents": ["x.md"]},
                {"id": "a", "query": "q2", "relevant_documents": ["y.md"]},
            ],
        )
        with pytest.raises(ValueError, match="Duplicate query id"):
            load_fixture(fixture)

    def test_documents_derived_from_passages(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{
                "query": "q",
                "relevant_passages": [
                    {"document": "x.md", "start_char": 0, "end_char": 10, "why": "states the answer"}
                ],
            }],
        )
        data = load_fixture(fixture)
        assert data["queries"][0]["relevant_documents"] == ["x.md"]


class TestEvaluate:
    def test_document_metrics_computed(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [
                {"id": "q1", "query": "q1", "relevant_documents": ["notes.txt"]},
                {"id": "q2", "query": "q2", "relevant_documents": ["notes.txt", "intro.md"]},
            ],
        )
        pipeline = FakePipeline(
            {
                "q1": _response("q1", [_chunk("notes.txt"), _chunk("other.py")]),
                "q2": _response("q2", [_chunk("notes.txt"), _chunk("intro.md")]),
            }
        )
        result = evaluate(pipeline, fixture, top_k=2, min_score=0.3)

        assert result["queries_evaluated"] == 2
        assert result["document_metrics"]["recall_at_k"] == 1.0
        assert result["document_metrics"]["ndcg_at_k"] == 1.0
        assert result["min_score"] == 0.3
        assert all(call["min_score"] == 0.3 for call in pipeline.calls)

    def test_passage_metrics_use_span_overlap(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{
                "id": "q1",
                "query": "q1",
                "relevant_documents": ["doc.md"],
                "relevant_passages": [
                    {
                        "document": "doc.md",
                        "start_char": 100,
                        "end_char": 200,
                        "quote": "the answer",
                        "why": "contains the answer",
                    }
                ],
            }],
        )
        pipeline = FakePipeline(
            {
                "q1": _response(
                    "q1",
                    [
                        _chunk("other.md", 100, 200, "other"),
                        _chunk("doc.md", 150, 250, "supporting"),
                    ],
                )
            }
        )
        result = evaluate(pipeline, fixture, top_k=3)

        assert result["passage_metrics"]["recall_at_k"] == 1.0
        assert result["passage_metrics"]["mrr"] == 0.5
        assert result["passage_metrics"]["precision_at_k"] == 0.5
        assert result["passage_metrics"]["ndcg_at_k"] == pytest.approx(0.6309, abs=1e-4)
        assert result["passage_labeled_queries"] == 1
        assert result["per_query"][0]["passage_hits"] == 1
        assert result["per_query"][0]["retrieved_chunks"][1]["supports_passages"] == [0]

    def test_one_chunk_can_satisfy_multiple_passages(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{
                "id": "q1",
                "query": "q1",
                "relevant_documents": ["doc.md"],
                "relevant_passages": [
                    {"document": "doc.md", "start_char": 0, "end_char": 100, "why": "first"},
                    {"document": "doc.md", "start_char": 120, "end_char": 220, "why": "second"},
                ],
            }],
        )
        pipeline = FakePipeline(
            {"q1": _response("q1", [_chunk("doc.md", 0, 250, "merged")])}
        )
        result = evaluate(pipeline, fixture, top_k=2)

        metrics = result["passage_metrics"]
        assert metrics["recall_at_k"] == 1.0
        assert metrics["mrr"] == 1.0
        assert metrics["ndcg_at_k"] == 1.0
        assert result["per_query"][0]["passage_hits"] == 2
        assert result["per_query"][0]["retrieved_chunks"][0]["supports_passages"] == [0, 1]

    def test_passage_overlap_threshold_is_respected(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{
                "id": "q1",
                "query": "q1",
                "relevant_documents": ["doc.md"],
                "relevant_passages": [
                    {"document": "doc.md", "start_char": 0, "end_char": 100, "why": "answer"}
                ],
            }],
        )
        pipeline = FakePipeline(
            {"q1": _response("q1", [_chunk("doc.md", 60, 200, "partial")])}
        )

        strict = evaluate(pipeline, fixture, top_k=1, passage_overlap=0.5)
        loose = evaluate(pipeline, fixture, top_k=1, passage_overlap=0.3)

        assert strict["passage_metrics"]["recall_at_k"] == 0.0
        assert loose["passage_metrics"]["recall_at_k"] == 1.0

    def test_unanswerable_abstention_metrics(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [
                {
                    "id": "q1",
                    "query": "q1",
                    "relevant_documents": ["doc.md"],
                },
                {
                    "id": "u1",
                    "query": "u1",
                    "answerable": False,
                    "why_unanswerable": "not indexed",
                },
            ],
        )
        pipeline = FakePipeline(
            {
                "q1": _response("q1", [_chunk("doc.md")]),
                "u1": _response("u1", [], accepted=False, status="below_threshold", top_score=0.2),
            }
        )
        result = evaluate(pipeline, fixture, top_k=1, min_score=0.5)
        abstention = result["abstention_metrics"]

        assert abstention["answerable_retrieval_rate"] == 1.0
        assert abstention["unanswerable_abstention_rate"] == 1.0
        assert abstention["abstention_accuracy"] == 1.0
        assert abstention["false_positives"] == []

    def test_false_positive_and_failure_inspection(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{
                "id": "u1",
                "query": "u1",
                "answerable": False,
                "why_unanswerable": "not indexed",
            }],
        )
        pipeline = FakePipeline(
            {"u1": _response("u1", [_chunk("other.md")], accepted=True, top_score=0.9)}
        )
        result = evaluate(pipeline, fixture, top_k=1, min_score=0.5)

        assert result["abstention_metrics"]["unanswerable_abstention_rate"] == 0.0
        assert result["abstention_metrics"]["false_positive_queries"] == 1
        assert result["failures"][0]["type"] == "accepted_unanswerable"
        assert result["document_metrics"]["precision_at_k"] is None

    def test_missing_passage_appears_in_failures(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{
                "id": "q1",
                "query": "q1",
                "relevant_documents": ["doc.md"],
                "relevant_passages": [
                    {"document": "doc.md", "start_char": 0, "end_char": 100, "why": "answer"}
                ],
            }],
        )
        pipeline = FakePipeline(
            {"q1": _response("q1", [_chunk("doc.md", 500, 600, "wrong-chunk")])}
        )
        result = evaluate(pipeline, fixture, top_k=1)

        assert result["passage_metrics"]["recall_at_k"] == 0.0
        assert result["failures"][0]["reasons"] == ["missing_passages"]
        assert result["failures"][0]["missing_passages"][0]["start_char"] == 0

    def test_top_k_validation(self, tmp_path):
        fixture = _write_fixture(
            tmp_path,
            [{"query": "q", "relevant_documents": ["x.md"]}],
        )
        with pytest.raises(ValueError, match="top_k"):
            evaluate(FakePipeline({}), fixture, top_k=0)
