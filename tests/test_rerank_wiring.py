"""Integration tests: retriever actually reranks when wired."""

from rag.embeddings.base import EmbeddingProvider
from rag.retrieval.reranker import KeywordOverlapReranker
from rag.retrieval.retriever import Retriever
from rag.vectorstore.base import VectorStore, SearchResult


class MockEmbedding(EmbeddingProvider):
    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]

    def dimension(self):
        return 3

    def model_info(self):
        return {}


class DeterministicStore(VectorStore):
    def __init__(self, items):
        self._items = items  # list of (id, text, score)

    def create_collection(self, dimension): pass
    def upsert(self, ids, vectors, texts, metadatas): pass
    def delete(self, ids): pass
    def delete_by_filter(self, filters): pass
    def count(self): return len(self._items)
    def collection_info(self): return {}

    def search(self, query_vector, top_k=10, filters=None):
        return [SearchResult(id=i, text=t, score=s, metadata={}) for i, t, s in self._items[:top_k]]


def test_reranker_fetches_candidates_and_ranks():
    store = DeterministicStore([
        ("1", "unrelated pancakes recipe with lots of sugar", 0.9),
        ("2", "the quick brown fox jumps over the lazy dog", 0.8),
        ("3", "another completely different document about pancakes and butter", 0.7),
        ("4", "brown fox dog text", 0.5),
    ])
    retriever = Retriever(MockEmbedding(), store, reranker=KeywordOverlapReranker(), candidate_multiplier=3)
    result = retriever.retrieve("brown fox dog", top_k=2)

    assert len(result.chunks) == 2
    # candidate fetch uses multiplier * top_k (6 here) so all items are available
    assert [c.id for c in result.chunks] == ["2", "4"]
    assert result.chunks[0].rank == 0
    assert result.chunks[1].rank == 1
    # ranks are dense and best-first regardless of reranker internals
    assert [c.rank for c in result.chunks] == [0, 1]


def test_reranker_off_keeps_retrieval_order():
    store = DeterministicStore([
        ("1", "alpha beta gamma", 0.9),
        ("2", "alpha", 0.8),
        ("3", "beta", 0.7),
    ])
    retriever = Retriever(MockEmbedding(), store, reranker=None, candidate_multiplier=3)
    result = retriever.retrieve("alpha", top_k=2)
    assert [c.id for c in result.chunks] == ["1", "2"]
