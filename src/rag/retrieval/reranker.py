"""Reranking of retrieved chunks based on query relevance."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RankedChunk:
    """A chunk after reranking, with its final position and score."""

    id: str
    text: str
    score: float
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class Reranker(ABC):
    """Re-score and re-order retrieved chunks for a query.

    All concrete rerankers must return the chunks sorted best-first with the
    ``rank`` field set to the returned sequence index (0, 1, 2, ...), so callers
    can rely on rank ordering without re-sorting.
    """

    @abstractmethod
    def rerank(self, query: str, chunks: list[dict[str, Any]]) -> list[RankedChunk]:
        """Rerank chunks based on relevance to query."""
        ...


_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


class KeywordOverlapReranker(Reranker):
    """Dependency-free overlap-aware reranker.

    Combines each chunk's original retrieval score (as a prior) with the share
    of distinct content words of the query that appear in the chunk. This is
    fully local and works offline - no model download required. For models that
    can access a cross-encoder (e.g. BAAI/bge-reranker via sentence-transformers),
    plug in a subclass here without touching anything else.
    """

    reranker_type = "keyword"

    def __init__(self, prior_weight: float = 0.6, overlap_weight: float = 0.4) -> None:
        if prior_weight < 0 or overlap_weight < 0:
            raise ValueError("prior_weight and overlap_weight must be non-negative")
        total = prior_weight + overlap_weight
        if total <= 0:
            raise ValueError("prior_weight + overlap_weight must be positive")
        self.prior_weight = prior_weight / total
        self.overlap_weight = overlap_weight / total

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}

    def rerank(self, query: str, chunks: list[dict[str, Any]]) -> list[RankedChunk]:
        if not chunks:
            return []

        query_tokens = self._tokens(query)

        scores: list[tuple[float, float, int]] = []  # (final, overlap, index)
        retrieval_scores = [float(c.get("score", 0.0)) for c in chunks]
        max_retrieval = max(retrieval_scores) or 1.0

        for i, chunk in enumerate(chunks):
            text_tokens = self._tokens(chunk.get("text", ""))
            overlap = (len(query_tokens & text_tokens) / len(query_tokens)) if query_tokens else 0.0
            prior = float(chunk.get("score", 0.0)) / max_retrieval
            final = self.prior_weight * prior + self.overlap_weight * overlap
            scores.append((final, overlap, i))

        best = sorted(scores, key=lambda s: s[0], reverse=True)

        ranked: list[RankedChunk] = []
        for rank, (final_score, _, orig_idx) in enumerate(best):
            chunk = chunks[orig_idx]
            metadata = {k: v for k, v in chunk.items() if k not in ("id", "text", "score")}
            ranked.append(
                RankedChunk(
                    id=chunk.get("id", ""),
                    text=chunk.get("text", ""),
                    score=final_score,
                    rank=rank,
                    metadata=metadata,
                )
            )
        return ranked


class CrossEncoderReranker(Reranker):
    """Learned local reranker using a Sentence Transformers CrossEncoder.

    The model scores each (query, chunk) pair jointly. It is loaded lazily on
    the first rerank call and cached by Sentence Transformers after download.
    Scores are ranking signals, not calibrated probabilities.
    """

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranker_type = "cross_encoder"

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, max_length: int = 512):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise RuntimeError(
                    "Cross-encoder reranking requires sentence-transformers; install the project dependencies"
                ) from e
            kwargs: dict[str, Any] = {"max_length": self.max_length}
            if self.device:
                kwargs["device"] = self.device
            self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def rerank(self, query: str, chunks: list[dict[str, Any]]) -> list[RankedChunk]:
        if not chunks:
            return []

        model = self._load_model()
        pairs = [(query, chunk.get("text", "")) for chunk in chunks]
        scores = model.predict(pairs, show_progress_bar=False)
        ranked_indices = sorted(range(len(chunks)), key=lambda i: float(scores[i]), reverse=True)

        ranked: list[RankedChunk] = []
        for rank, index in enumerate(ranked_indices):
            chunk = chunks[index]
            metadata = {k: v for k, v in chunk.items() if k not in ("id", "text", "score")}
            ranked.append(
                RankedChunk(
                    id=chunk.get("id", ""),
                    text=chunk.get("text", ""),
                    score=float(scores[index]),
                    rank=rank,
                    metadata=metadata,
                )
            )
        return ranked
