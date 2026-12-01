"""Tests for retrieval accuracy evaluation and fixtures."""

import json
from pathlib import Path

import pytest

from rag.evaluation import evaluate, load_fixture


def _mock_pipeline(doc_map):
    class FakePipeline:
        def search(self, query, top_k=10, filters=None):
            hits = [d for d in doc_map if query.lower() in d.lower() or True]
            # deterministic: return top chunks carrying each document once
            return {
                "query": query,
                "total_found": len(doc_map),
                "chunks": [
                    {"id": f"chunk-{doc}-1", "text": "...", "score": 0.9,
                     "rank": i, "metadata": {"source_document": doc, "chunk_index": 0}}
                    for i, doc in enumerate(list(doc_map.keys())[:top_k])
                ],
            }

    return FakePipeline()


class TestLoadFixture:
    def test_list_fixture(self, tmp_path):
        f = tmp_path / "q.json"
        f.write_text(json.dumps([{"query": "a", "relevant_documents": ["x.txt"]}]))
        data = load_fixture(f)
        assert data["queries"][0]["query"] == "a"
        assert data["queries"][0]["relevant_documents"] == ["x.txt"]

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


class TestEvaluate:
    def test_metrics_computed(self, tmp_path):
        doc_map = {"notes.txt": "alpha", "intro.md": "beta", "other.py": "gamma"}
        fixture = tmp_path / "fix.json"
        fixture.write_text(json.dumps({
            "queries": [
                {"query": "q1", "relevant_documents": ["notes.txt"]},
                {"query": "q2", "relevant_documents": ["notes.txt", "intro.md"]},
            ]
        }))
        pipeline = _mock_pipeline(doc_map)
        result = evaluate(pipeline, fixture, top_k=3)

        assert result["queries_evaluated"] == 2
        for i, q in enumerate(result["per_query"]):
            assert len(q["retrieved"]) <= 3
        assert result["recall_at_k"] > 0
        assert result["precision_at_k"] > 0
