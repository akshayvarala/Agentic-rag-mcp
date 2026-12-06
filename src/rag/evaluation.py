"""Retrieval accuracy evaluation for chunks of queries against a fixture.

Fixture schema (JSON):
    {
      "queries": [
        {"query": "What is retrieval augmented generation?",
         "relevant_documents": ["notes.txt", "intro.md"]}
      ]
    }

Metrics (documented in the module docstring and README):
  - precision@k: relevant distinct documents retrieved in the top-k chunks /
                 distinct documents returned in those chunks
  - recall@k:    distinct relevant documents retrieved in top-k / total distinct
               relevant documents expected for the query
  - MRR:         mean reciprocal rank of the first relevant distinct document
                 in the ranked list (0 when nothing relevant appears)
  - nDCG@k:      normalized discounted cumulative gain for binary document relevance
"""

import json
import math
from pathlib import Path
from typing import Any

from rag.logging import get_logger

log = get_logger("evaluation")


def load_fixture(path: Path) -> dict[str, Any]:
    """Load a query/relevance fixture from disk."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "queries" in data:
        queries = data["queries"]
    elif isinstance(data, list):
        queries = data
    else:
        raise ValueError(f"Fixture must be a JSON list or a dict with a 'queries' key: {path}")

    normalized = []
    for i, entry in enumerate(queries):
        if not isinstance(entry, dict) or "query" not in entry:
            raise ValueError(f"Query entry #{i} is missing 'query': {entry!r}")
        relevant = entry.get("relevant_documents", entry.get("relevant", []))
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(f"Query entry #{i} has no relevant_documents: {entry!r}")
        normalized.append({"query": str(entry["query"]), "relevant_documents": [str(d) for d in relevant]})

    if not normalized:
        raise ValueError("Fixture contains no queries")
    return {"queries": normalized}


def _normalize_doc_name(value: str) -> str:
    return value.strip().lower()


def evaluate(pipeline: Any, fixture_path: Path | str, top_k: int = 10) -> dict[str, Any]:
    """Run the accuracy evaluation against a pipeline.

    Relevant documents are matched by the ``source_document`` metadata on
    retrieved chunks (case-insensitive). Every query is searched with the same
    reranker configuration as normal searches (the pipeline's own), unless the
    caller disables reranking via the CLI/MCP toggle.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    fixture = load_fixture(Path(fixture_path))

    per_query: list[dict[str, Any]] = []
    precisions: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []

    for entry in fixture["queries"]:
        query = entry["query"]
        relevant = {_normalize_doc_name(d) for d in entry["relevant_documents"]}

        result = pipeline.search(query, top_k=top_k)
        ranked_docs: list[str] = []
        seen: set[str] = set()
        first_rank = None

        for chunk in result["chunks"]:
            doc = _normalize_doc_name(chunk.get("metadata", {}).get("source_document", ""))
            if not doc:
                continue
            if doc not in seen:
                seen.add(doc)
                ranked_docs.append(doc)
                if first_rank is None and doc in relevant:
                    first_rank = len(ranked_docs)

        hits = sum(1 for d in seen if d in relevant)
        precision = hits / len(ranked_docs) if ranked_docs else 0.0
        recall = hits / len(relevant)
        mrr = 1.0 / first_rank if first_rank else 0.0
        dcg = sum(1.0 / math.log2(rank + 2) for rank, doc in enumerate(ranked_docs[:top_k]) if doc in relevant)
        ideal_hits = min(len(relevant), top_k)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
        ndcg = dcg / idcg if idcg else 0.0

        precisions.append(precision)
        recalls.append(recall)
        mrrs.append(mrr)
        ndcgs.append(ndcg)

        per_query.append({
            "query": query,
            "relevant": sorted(relevant),
            "retrieved": ranked_docs,
            "hits": hits,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "reciprocal_rank": mrr,
            "ndcg_at_k": ndcg,
        })

    n = len(per_query)

    return {
        "top_k": top_k,
        "queries_evaluated": n,
        "precision_at_k": round(sum(precisions) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mean_reciprocal_rank": round(sum(mrrs) / n, 4),
        "ndcg_at_k": round(sum(ndcgs) / n, 4),
        "per_query": per_query,
    }
