"""Retrieval logic with optional reranking."""

import math
from dataclasses import dataclass, field
from typing import Any

from rag.embeddings.base import EmbeddingProvider
from rag.errors import RetrievalError
from rag.logging import get_logger
from rag.retrieval.reranker import Reranker, RankedChunk
from rag.vectorstore.base import VectorStore

log = get_logger("retrieval")


@dataclass
class RetrievalResult:
    chunks: list[RankedChunk]
    query: str
    total_found: int = 0
    top_score: float | None = None
    min_score: float | None = None
    abstained: bool = False
    status: str = "ok"


class Retriever:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        reranker: Reranker | None = None,
        candidate_multiplier: int = 3,
    ):
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._reranker = reranker
        self._candidate_multiplier = max(1, candidate_multiplier)

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> RetrievalResult:
        if not query.strip():
            raise RetrievalError("Query cannot be empty")
        if top_k <= 0:
            raise RetrievalError("top_k must be a positive integer")
        if min_score is not None and (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not math.isfinite(float(min_score))
        ):
            raise RetrievalError("min_score must be a finite number or None")

        log.info("Retrieving for query: %s (top_k=%d)", query[:80], top_k)

        query_embedding = self._embedding_provider.embed_query(query)

        fetch_k = top_k * self._candidate_multiplier if self._reranker else top_k
        search_results = self._vector_store.search(
            query_vector=query_embedding,
            top_k=fetch_k,
            filters=filters,
        )

        top_score = max((float(result.score) for result in search_results), default=None)

        if not search_results:
            return RetrievalResult(
                chunks=[],
                query=query,
                total_found=0,
                top_score=None,
                min_score=min_score,
                abstained=True,
                status="no_results",
            )

        if min_score is not None and top_score is not None and top_score < min_score:
            log.info(
                "Abstaining: top dense score %.4f is below threshold %.4f",
                top_score,
                min_score,
            )
            return RetrievalResult(
                chunks=[],
                query=query,
                total_found=len(search_results),
                top_score=top_score,
                min_score=min_score,
                abstained=True,
                status="below_threshold",
            )

        chunks_for_rerank = [
            {"id": r.id, "text": r.text, "score": r.score, **r.metadata}
            for r in search_results
        ]

        if self._reranker and chunks_for_rerank:
            ranked = self._reranker.rerank(query, chunks_for_rerank)[:top_k]
            # guarantee best-first ordering regardless of reranker behaviour
            ranked = sorted(ranked, key=lambda c: c.rank)
            for i, chunk in enumerate(ranked):
                chunk.rank = i
        else:
            ranked = [
                RankedChunk(
                    id=c["id"],
                    text=c["text"],
                    score=c["score"],
                    rank=i,
                    metadata={k: v for k, v in c.items() if k not in ("id", "text", "score")},
                )
                for i, c in enumerate(chunks_for_rerank[:top_k])
            ]

        log.info("Retrieved %d chunks (total found: %d)", len(ranked), len(search_results))

        return RetrievalResult(
            chunks=ranked,
            query=query,
            total_found=len(search_results),
            top_score=top_score,
            min_score=min_score,
            abstained=False,
            status="ok",
        )
