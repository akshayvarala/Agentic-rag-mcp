"""Tests for the reranker implementation and its wiring."""

import pytest

from rag.retrieval.reranker import KeywordOverlapReranker, RankedChunk, Reranker


class TestKeywordOverlapReranker:
    def test_sorts_best_first(self):
        reranker = KeywordOverlapReranker()
        chunks = [
            {"id": "low", "text": "completely unrelated recipe for pancakes", "score": 0.2},
            {"id": "high", "text": "the quick brown fox jumps over the lazy dog", "score": 0.8},
        ]
        out = reranker.rerank("brown fox dog", chunks)
        assert out[0].id == "high"
        assert out[0].rank == 0
        assert out[1].id == "low"
        assert out[1].rank == 1

    def test_ranked_chunk_metadata_preserved(self):
        reranker = KeywordOverlapReranker()
        chunk = {"id": "1", "text": "some text", "score": 0.5, "source_document": "a.txt", "chunk_index": 3}
        out = reranker.rerank("some query", [chunk])
        assert out[0].rank == 0
        assert out[0].metadata["source_document"] == "a.txt"
        assert out[0].metadata["chunk_index"] == 3
        # retrieval-time fields must not leak into metadata
        assert "text" not in out[0].metadata
        assert "score" not in out[0].metadata

    def test_invalid_weights(self):
        with pytest.raises(ValueError):
            KeywordOverlapReranker(prior_weight=-1, overlap_weight=1)
        with pytest.raises(ValueError):
            KeywordOverlapReranker(prior_weight=0, overlap_weight=0)

    def test_empty_chunks(self):
        assert KeywordOverlapReranker().rerank("query", []) == []
