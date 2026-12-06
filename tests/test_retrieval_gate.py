"""Tests for retrieval abstention and dense score gating."""

import pytest

from rag.embeddings.base import EmbeddingProvider
from rag.retrieval.reranker import KeywordOverlapReranker
from rag.retrieval.retriever import Retriever
from rag.vectorstore.base import SearchResult, VectorStore


class MockEmbedding(EmbeddingProvider):
    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]

    def dimension(self):
        return 3

    def model_info(self):
        return {}


class FixedStore(VectorStore):
    def __init__(self, items):
        self.items = items

    def create_collection(self, dimension):
        pass

    def upsert(self, ids, vectors, texts, metadatas):
        pass

    def search(self, query_vector, top_k=10, filters=None):
        return [
            SearchResult(id=id, text=text, score=score, metadata={})
            for id, text, score in self.items[:top_k]
        ]

    def delete(self, ids):
        pass

    def delete_by_filter(self, filters):
        pass

    def count(self):
        return len(self.items)

    def collection_info(self):
        return {}


def test_below_threshold_abstains_without_chunks():
    retriever = Retriever(
        MockEmbedding(),
        FixedStore([("1", "relevant text", 0.4), ("2", "other", 0.3)]),
    )
    result = retriever.retrieve("query", top_k=2, min_score=0.5)

    assert result.abstained is True
    assert result.status == "below_threshold"
    assert result.top_score == 0.4
    assert result.chunks == []
    assert result.total_found == 2


def test_threshold_pass_returns_chunks():
    retriever = Retriever(
        MockEmbedding(),
        FixedStore([("1", "relevant text", 0.8), ("2", "other", 0.3)]),
    )
    result = retriever.retrieve("query", top_k=2, min_score=0.5)

    assert result.abstained is False
    assert result.status == "ok"
    assert result.top_score == 0.8
    assert len(result.chunks) == 2


def test_empty_index_is_no_results():
    retriever = Retriever(MockEmbedding(), FixedStore([]))
    result = retriever.retrieve("query", min_score=0.5)

    assert result.abstained is True
    assert result.status == "no_results"
    assert result.top_score is None


def test_gate_uses_dense_score_before_reranking():
    retriever = Retriever(
        MockEmbedding(),
        FixedStore(
            [
                ("1", "unrelated pancakes recipe", 0.9),
                ("2", "query terms in this chunk", 0.7),
            ]
        ),
        reranker=KeywordOverlapReranker(),
        candidate_multiplier=2,
    )
    result = retriever.retrieve("query terms", top_k=1, min_score=0.8)

    assert result.status == "ok"
    assert result.top_score == 0.9
    assert result.chunks[0].id == "2"


@pytest.mark.parametrize(
    "min_score", ["0.5", object(), True, float("nan"), float("inf")]
)
def test_invalid_threshold_rejected(min_score):
    retriever = Retriever(MockEmbedding(), FixedStore([("1", "text", 0.9)]))
    with pytest.raises(Exception, match="min_score must be a finite number"):
        retriever.retrieve("query", min_score=min_score)
