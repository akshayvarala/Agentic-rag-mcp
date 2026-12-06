"""Retrieval evaluation for document, passage, and abstention behavior.

Fixture schema (JSON):
    {
      "schema_version": 2,
      "queries": [
        {
          "id": "q1",
          "query": "What is retrieval augmented generation?",
          "category": "fact_lookup",
          "answerable": true,
          "relevant_documents": ["notes.txt"],
          "relevant_passages": [
            {
              "document": "notes.txt",
              "start_char": 120,
              "end_char": 340,
              "quote": "Retrieval augmented generation ...",
              "why": "This sentence states the definition the query asks for."
            }
          ]
        },
        {
          "id": "u1",
          "query": "What is the refund window for the enterprise plan?",
          "category": "unanswerable",
          "answerable": false,
          "relevant_documents": [],
          "relevant_passages": [],
          "why_unanswerable": "No indexed document contains a refund policy."
        }
      ]
    }

Version 1 fixtures with only ``relevant_documents`` remain supported.

Metrics:
  - Document metrics rank distinct source documents by their first chunk.
  - Passage metrics match chunks to labeled character spans. A chunk supports a
    passage when it covers at least ``passage_overlap`` of that span. nDCG
    credits each newly covered passage at the rank of the first chunk that
    supports it, so one chunk may satisfy several passages.
  - Abstention metrics compare whether evidence was returned with whether the
    query is answerable. A threshold is only useful when measured on queries
    whose evidence is absent from the index.

Spans refer to the normalized Markdown that the chunker reads, not to the
original PDF/DOCX byte stream. Label the source document that appears in
``source_document`` metadata.
"""

import json
import math
import time
from pathlib import Path
from typing import Any

from rag.logging import get_logger

log = get_logger("evaluation")

DEFAULT_PASSAGE_OVERLAP = 0.5


def _error(message: str) -> ValueError:
    return ValueError(message)


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _normalize_passage(raw: Any, query_index: int, passage_index: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise _error(f"Query entry #{query_index} passage #{passage_index} must be an object")

    document = str(raw.get("document") or raw.get("source_document") or "").strip()
    if not document:
        raise _error(
            f"Query entry #{query_index} passage #{passage_index} needs a 'document'"
        )

    chunk_id = raw.get("chunk_id")
    chunk_id = str(chunk_id).strip() if chunk_id is not None else None
    if chunk_id == "":
        chunk_id = None

    start_char = _coerce_int(raw.get("start_char"))
    end_char = _coerce_int(raw.get("end_char"))
    has_span = start_char is not None or end_char is not None

    if chunk_id is None and not has_span:
        raise _error(
            f"Query entry #{query_index} passage #{passage_index} needs a chunk_id "
            "or start_char/end_char"
        )
    if has_span:
        if start_char is None or end_char is None:
            raise _error(
                f"Query entry #{query_index} passage #{passage_index} needs both "
                "start_char and end_char"
            )
        if start_char < 0 or end_char <= start_char:
            raise _error(
                f"Query entry #{query_index} passage #{passage_index} has an invalid "
                f"span [{start_char}, {end_char})"
            )

    quote = raw.get("quote")
    why = raw.get("why") or raw.get("explanation")
    normalized_document = raw.get("normalized_document") or raw.get("normalized_path")
    return {
        "document": document,
        "normalized_document": (
            str(normalized_document) if normalized_document is not None else None
        ),
        "chunk_id": chunk_id,
        "start_char": start_char,
        "end_char": end_char,
        "quote": str(quote) if quote is not None else None,
        "why": str(why) if why is not None else None,
    }


def load_fixture(path: Path) -> dict[str, Any]:
    """Load and validate a retrieval fixture from disk.

    The returned structure preserves version 1 keys and adds defaults for
    ``id``, ``category``, ``answerable``, and ``relevant_passages``.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "queries" in data:
        queries = data["queries"]
        schema_version = _coerce_int(data.get("schema_version")) or 1
    elif isinstance(data, list):
        queries = data
        schema_version = 1
    else:
        raise _error(f"Fixture must be a JSON list or a dict with a 'queries' key: {path}")

    if not isinstance(queries, list) or not queries:
        raise _error("Fixture contains no queries")

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for i, entry in enumerate(queries):
        if not isinstance(entry, dict) or "query" not in entry:
            raise _error(f"Query entry #{i} is missing 'query': {entry!r}")

        query = str(entry["query"]).strip()
        if not query:
            raise _error(f"Query entry #{i} has an empty 'query'")

        query_id = str(entry.get("id") or f"q{i + 1}").strip()
        if not query_id:
            raise _error(f"Query entry #{i} has an empty 'id'")
        if query_id in seen_ids:
            raise _error(f"Duplicate query id: {query_id!r}")
        seen_ids.add(query_id)

        answerable = entry.get("answerable", True)
        if not isinstance(answerable, bool):
            raise _error(f"Query entry #{i} 'answerable' must be a boolean")

        relevant_raw = entry.get("relevant_documents", entry.get("relevant", []))
        if not isinstance(relevant_raw, list):
            raise _error(f"Query entry #{i} 'relevant_documents' must be a list")
        relevant_documents = [str(document) for document in relevant_raw]

        passages_raw = entry.get("relevant_passages", [])
        if passages_raw is None:
            passages_raw = []
        if not isinstance(passages_raw, list):
            raise _error(f"Query entry #{i} 'relevant_passages' must be a list")
        relevant_passages = [
            _normalize_passage(passage, i, passage_index)
            for passage_index, passage in enumerate(passages_raw)
        ]

        if answerable:
            if not relevant_documents and relevant_passages:
                relevant_documents = sorted({p["document"] for p in relevant_passages})
            if not relevant_documents and not relevant_passages:
                raise _error(
                    f"Answerable query entry #{i} needs relevant_documents or "
                    "relevant_passages"
                )
        else:
            if relevant_documents or relevant_passages:
                raise _error(
                    f"Unanswerable query entry #{i} must not declare relevant documents "
                    "or passages"
                )

        normalized.append(
            {
                "id": query_id,
                "query": query,
                "category": str(entry.get("category") or "unspecified"),
                "answerable": answerable,
                "relevant_documents": relevant_documents,
                "relevant_passages": relevant_passages,
                "why_unanswerable": entry.get("why_unanswerable"),
            }
        )

    return {"schema_version": schema_version, "queries": normalized}


def _normalize_doc_name(value: str) -> str:
    return value.strip().lower()


def _chunk_document(chunk: dict[str, Any]) -> str:
    return _normalize_doc_name(str(chunk.get("metadata", {}).get("source_document", "")))


def _chunk_span(chunk: dict[str, Any]) -> tuple[int, int] | None:
    metadata = chunk.get("metadata", {})
    start = _coerce_int(metadata.get("start_char"))
    end = _coerce_int(metadata.get("end_char"))
    if start is None or end is None or end <= start:
        return None
    return start, end


def chunk_supports_passage(
    chunk: dict[str, Any],
    passage: dict[str, Any],
    min_overlap: float = DEFAULT_PASSAGE_OVERLAP,
) -> bool:
    """Return whether a retrieved chunk covers enough of a labeled passage."""
    if passage.get("chunk_id") is not None and str(chunk.get("id", "")) == passage["chunk_id"]:
        return True

    if _chunk_document(chunk) != _normalize_doc_name(passage["document"]):
        return False

    chunk_span = _chunk_span(chunk)
    passage_start = passage.get("start_char")
    passage_end = passage.get("end_char")
    if chunk_span is None or passage_start is None or passage_end is None:
        return False

    overlap = max(0, min(chunk_span[1], passage_end) - max(chunk_span[0], passage_start))
    if overlap <= 0:
        return False
    passage_length = passage_end - passage_start
    return overlap / passage_length >= min_overlap


def _ranking_metrics(relevant: set[str], ranked: list[str], k: int) -> dict[str, float]:
    ranked = ranked[:k]
    hits = [rank for rank, item in enumerate(ranked, start=1) if item in relevant]
    precision = len(hits) / len(ranked) if ranked else 0.0
    recall = len(hits) / len(relevant) if relevant else 0.0
    reciprocal_rank = 1.0 / hits[0] if hits else 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank in hits)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = min(1.0, dcg / idcg) if idcg else 0.0
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": reciprocal_rank,
        "ndcg_at_k": ndcg,
    }


def _passage_metrics(
    chunks: list[dict[str, Any]],
    passages: list[dict[str, Any]],
    k: int,
    min_overlap: float,
) -> tuple[dict[str, float] | None, int, list[list[int]]]:
    if not passages:
        return None, 0, []

    supports: list[list[int]] = []
    hit_passages: set[int] = set()
    relevant_chunk_ranks: list[int] = []
    dcg = 0.0

    for rank, chunk in enumerate(chunks[:k], start=1):
        chunk_supports = [
            index
            for index, passage in enumerate(passages)
            if chunk_supports_passage(chunk, passage, min_overlap=min_overlap)
        ]
        supports.append(chunk_supports)
        if chunk_supports:
            relevant_chunk_ranks.append(rank)
            newly_covered = [
                index for index in chunk_supports if index not in hit_passages
            ]
            if newly_covered:
                # A single chunk may cover several labeled passages. Credit each
                # newly covered passage at that chunk's rank so merged evidence
                # can still reach the ideal nDCG.
                dcg += len(newly_covered) / math.log2(rank + 1)
            hit_passages.update(chunk_supports)

    precision = len(relevant_chunk_ranks) / len(chunks[:k]) if chunks else 0.0
    recall = len(hit_passages) / len(passages)
    reciprocal_rank = 1.0 / relevant_chunk_ranks[0] if relevant_chunk_ranks else 0.0
    ideal_hits = min(len(passages), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = min(1.0, dcg / idcg) if idcg else 0.0
    return (
        {
            "precision_at_k": precision,
            "recall_at_k": recall,
            "mrr": reciprocal_rank,
            "ndcg_at_k": ndcg,
        },
        len(hit_passages),
        supports,
    )


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _latency_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_ms": None, "p50_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    ordered = sorted(values)
    index_50 = min(len(ordered) - 1, max(0, round(0.50 * (len(ordered) - 1))))
    index_95 = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
    return {
        "mean_ms": round(sum(ordered) / len(ordered), 3),
        "p50_ms": round(ordered[index_50], 3),
        "p95_ms": round(ordered[index_95], 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _accepted(result: dict[str, Any]) -> bool:
    if "abstained" in result:
        return not bool(result["abstained"])
    return bool(result.get("chunks"))


def evaluate(
    pipeline: Any,
    fixture_path: Path | str,
    top_k: int = 10,
    min_score: float | None = None,
    passage_overlap: float = DEFAULT_PASSAGE_OVERLAP,
) -> dict[str, Any]:
    """Run retrieval evaluation against a pipeline.

    ``min_score`` is a dense cosine-similarity floor. When omitted, the
    pipeline's configured threshold is used. Pass ``0.0`` or another explicit
    value to compare thresholds; pass ``None`` with no configured threshold to
    measure un-gated retrieval.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not 0.0 <= passage_overlap <= 1.0:
        raise ValueError("passage_overlap must be between 0.0 and 1.0")

    fixture = load_fixture(Path(fixture_path))
    per_query: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    document_precisions: list[float] = []
    document_recalls: list[float] = []
    document_mrrs: list[float] = []
    document_ndcgs: list[float] = []

    passage_precisions: list[float] = []
    passage_recalls: list[float] = []
    passage_mrrs: list[float] = []
    passage_ndcgs: list[float] = []

    answerable_count = 0
    unanswerable_count = 0
    answerable_accepted = 0
    unanswerable_abstained = 0
    false_positive_queries: list[dict[str, Any]] = []
    false_negative_queries: list[dict[str, Any]] = []
    observed_thresholds: set[float | None] = set()

    for entry in fixture["queries"]:
        query = entry["query"]
        answerable = entry["answerable"]
        relevant_documents = {_normalize_doc_name(d) for d in entry["relevant_documents"]}

        started = time.perf_counter()
        result = pipeline.search(query, top_k=top_k, min_score=min_score)
        latency_ms = (time.perf_counter() - started) * 1000.0
        chunks = result.get("chunks", [])
        accepted = _accepted(result)
        observed_thresholds.add(result.get("min_score"))

        ranked_documents: list[str] = []
        seen_documents: set[str] = set()
        for chunk in chunks:
            document = _chunk_document(chunk)
            if not document:
                continue
            if document not in seen_documents:
                seen_documents.add(document)
                ranked_documents.append(document)

        document_metrics: dict[str, float] | None = None
        passage_metrics: dict[str, float] | None = None
        passage_hits = 0
        passage_supports: list[list[int]] = []
        missing_passages: list[dict[str, Any]] = []

        if answerable:
            answerable_count += 1
            document_metrics = _ranking_metrics(relevant_documents, ranked_documents, top_k)
            passage_metrics, passage_hits, passage_supports = _passage_metrics(
                chunks, entry["relevant_passages"], top_k, passage_overlap
            )

            document_precisions.append(document_metrics["precision_at_k"])
            document_recalls.append(document_metrics["recall_at_k"])
            document_mrrs.append(document_metrics["mrr"])
            document_ndcgs.append(document_metrics["ndcg_at_k"])

            if passage_metrics is not None:
                passage_precisions.append(passage_metrics["precision_at_k"])
                passage_recalls.append(passage_metrics["recall_at_k"])
                passage_mrrs.append(passage_metrics["mrr"])
                passage_ndcgs.append(passage_metrics["ndcg_at_k"])

                hit_indices = {
                    index for support in passage_supports for index in support
                }
                missing_passages = [
                    passage
                    for index, passage in enumerate(entry["relevant_passages"])
                    if index not in hit_indices
                ]

            missing_documents = sorted(relevant_documents - seen_documents)
            failure_reasons = []
            if not accepted:
                failure_reasons.append("answerable_query_abstained")
            if missing_documents:
                failure_reasons.append("missing_documents")
            if missing_passages:
                failure_reasons.append("missing_passages")
            if failure_reasons:
                failure = {
                    "type": "answerable_query_failure",
                    "id": entry["id"],
                    "query": query,
                    "reasons": failure_reasons,
                    "missing_documents": missing_documents,
                    "missing_passages": missing_passages,
                    "status": result.get("status"),
                    "top_score": result.get("top_score"),
                }
                failures.append(failure)
                if not accepted:
                    false_negative_queries.append(failure)
        else:
            unanswerable_count += 1
            if not accepted:
                unanswerable_abstained += 1
            else:
                failure = {
                    "type": "accepted_unanswerable",
                    "id": entry["id"],
                    "query": query,
                    "reasons": ["accepted_unanswerable"],
                    "status": result.get("status"),
                    "top_score": result.get("top_score"),
                    "retrieved": ranked_documents,
                }
                failures.append(failure)
                false_positive_queries.append(failure)

        if answerable and accepted:
            answerable_accepted += 1

        retrieved_chunks = []
        for rank, chunk in enumerate(chunks):
            metadata = chunk.get("metadata", {})
            retrieved_chunks.append(
                {
                    "id": chunk.get("id"),
                    "rank": rank,
                    "score": chunk.get("score"),
                    "document": metadata.get("source_document"),
                    "chunk_index": metadata.get("chunk_index"),
                    "start_char": metadata.get("start_char"),
                    "end_char": metadata.get("end_char"),
                    "supports_passages": passage_supports[rank] if rank < len(passage_supports) else [],
                }
            )

        per_query.append(
            {
                "id": entry["id"],
                "query": query,
                "category": entry["category"],
                "answerable": answerable,
                "relevant": sorted(relevant_documents),
                "relevant_documents": entry["relevant_documents"],
                "relevant_passages": entry["relevant_passages"],
                "retrieved": ranked_documents,
                "retrieved_chunks": retrieved_chunks,
                "hits": len(relevant_documents & seen_documents),
                "document_hits": len(relevant_documents & seen_documents),
                "passage_hits": passage_hits,
                "document_metrics": document_metrics,
                "passage_metrics": passage_metrics,
                "precision_at_k": document_metrics["precision_at_k"] if document_metrics else None,
                "recall_at_k": document_metrics["recall_at_k"] if document_metrics else None,
                "reciprocal_rank": document_metrics["mrr"] if document_metrics else None,
                "ndcg_at_k": document_metrics["ndcg_at_k"] if document_metrics else None,
                "accepted": accepted,
                "abstained": not accepted,
                "status": result.get("status"),
                "top_score": result.get("top_score"),
                "min_score": result.get("min_score"),
                "latency_ms": round(latency_ms, 3),
                "missing_passages": missing_passages,
            }
        )

    document_metrics = {
        "precision_at_k": _mean(document_precisions),
        "recall_at_k": _mean(document_recalls),
        "mrr": _mean(document_mrrs),
        "ndcg_at_k": _mean(document_ndcgs),
    }
    passage_metrics = (
        {
            "precision_at_k": _mean(passage_precisions),
            "recall_at_k": _mean(passage_recalls),
            "mrr": _mean(passage_mrrs),
            "ndcg_at_k": _mean(passage_ndcgs),
        }
        if passage_precisions
        else None
    )

    if len(observed_thresholds) == 1:
        observed_min_score = next(iter(observed_thresholds))
    else:
        observed_min_score = None

    abstention_metrics = {
        "min_score": observed_min_score,
        "answerable_queries": answerable_count,
        "unanswerable_queries": unanswerable_count,
        "answerable_retrieval_rate": (
            answerable_accepted / answerable_count if answerable_count else None
        ),
        "unanswerable_abstention_rate": (
            unanswerable_abstained / unanswerable_count if unanswerable_count else None
        ),
        "abstention_accuracy": (
            (answerable_accepted + unanswerable_abstained)
            / (answerable_count + unanswerable_count)
            if answerable_count + unanswerable_count
            else None
        ),
        "false_positive_queries": len(false_positive_queries),
        "false_negative_queries": len(false_negative_queries),
        "false_positives": false_positive_queries,
        "false_negatives": false_negative_queries,
    }

    latencies = [query["latency_ms"] for query in per_query]

    return {
        "schema_version": fixture["schema_version"],
        "top_k": top_k,
        "passage_overlap": passage_overlap,
        "queries_evaluated": len(per_query),
        "answerable_queries": answerable_count,
        "unanswerable_queries": unanswerable_count,
        "min_score": observed_min_score,
        "document_metrics": document_metrics,
        "passage_metrics": passage_metrics,
        "passage_labeled_queries": len(passage_precisions),
        "abstention_metrics": abstention_metrics,
        "latency_ms": _latency_stats(latencies),
        # Legacy top-level fields describe document retrieval.
        "precision_at_k": document_metrics["precision_at_k"],
        "recall_at_k": document_metrics["recall_at_k"],
        "mean_reciprocal_rank": document_metrics["mrr"],
        "ndcg_at_k": document_metrics["ndcg_at_k"],
        "failures": failures,
        "per_query": per_query,
    }
