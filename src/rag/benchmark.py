"""Compare retrieval configurations on the same fixture and index.

The comparison keeps embedding model, chunking, collection, filters, and top-k
fixed while changing only the reranker. It reports document and passage
metrics, abstention behavior, per-query failures, latency, and approximate
process memory. It does not select a default automatically.
"""

import datetime as _datetime
import platform
from pathlib import Path
from typing import Any

from rag.evaluation import DEFAULT_PASSAGE_OVERLAP, evaluate
from rag.resources import memory_delta, snapshot_memory


def _build_reranker(name: str, cross_encoder_model: str, device: str | None):
    if name == "dense":
        return None
    if name == "keyword":
        from rag.retrieval.reranker import KeywordOverlapReranker

        return KeywordOverlapReranker()
    if name == "cross_encoder":
        from rag.retrieval.reranker import CrossEncoderReranker

        return CrossEncoderReranker(model_name=cross_encoder_model, device=device)
    raise ValueError(
        f"Unknown reranker {name!r}; choose dense, keyword, or cross_encoder"
    )


def _metric(result: dict[str, Any], section: str, name: str) -> float | None:
    group = result.get(section)
    if not isinstance(group, dict):
        return None
    value = group.get(name)
    return float(value) if isinstance(value, (int, float)) else None


def _delta(current: float | None, baseline: float | None) -> float | None:
    if current is None or baseline is None:
        return None
    return round(current - baseline, 4)


def _deltas_vs_dense(
    current: dict[str, Any], dense: dict[str, Any]
) -> dict[str, float | None]:
    pairs = {
        "document_precision_at_k": ("document_metrics", "precision_at_k"),
        "document_recall_at_k": ("document_metrics", "recall_at_k"),
        "document_mrr": ("document_metrics", "mrr"),
        "document_ndcg_at_k": ("document_metrics", "ndcg_at_k"),
        "passage_precision_at_k": ("passage_metrics", "precision_at_k"),
        "passage_recall_at_k": ("passage_metrics", "recall_at_k"),
        "passage_mrr": ("passage_metrics", "mrr"),
        "passage_ndcg_at_k": ("passage_metrics", "ndcg_at_k"),
        "unanswerable_abstention_rate": ("abstention_metrics", "unanswerable_abstention_rate"),
    }
    deltas = {
        label: _delta(_metric(current, section, name), _metric(dense, section, name))
        for label, (section, name) in pairs.items()
    }
    deltas["p95_latency_ms"] = _delta(
        current.get("latency_ms", {}).get("p95_ms"),
        dense.get("latency_ms", {}).get("p95_ms"),
    )
    current_rss = current.get("memory", {}).get("rss_delta_mb")
    dense_rss = dense.get("memory", {}).get("rss_delta_mb")
    deltas["rss_delta_mb"] = _delta(current_rss, dense_rss)
    return deltas


def _best_by(results: dict[str, dict[str, Any]], section: str, metric: str) -> str | None:
    best_value: float | None = None
    best_name: str | None = None
    for name, result in results.items():
        value = _metric(result, section, metric)
        if value is not None and (best_value is None or value > best_value):
            best_value = value
            best_name = name
    return best_name


def compare_rerankers(
    pipeline: Any,
    fixture_path: Path | str,
    top_k: int = 5,
    min_score: float | None = None,
    passage_overlap: float = DEFAULT_PASSAGE_OVERLAP,
    rerankers: list[str] | None = None,
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
    device: str | None = None,
    candidate_multiplier: int | None = None,
) -> dict[str, Any]:
    """Run the same fixture through several reranker configurations."""
    names = (
        list(rerankers)
        if rerankers is not None
        else ["dense", "keyword", "cross_encoder"]
    )
    if not names:
        raise ValueError("At least one reranker configuration is required")

    original_reranker = pipeline.reranker
    original_multiplier = pipeline.candidate_multiplier
    effective_multiplier = (
        candidate_multiplier
        if candidate_multiplier is not None
        else original_multiplier
    )
    if candidate_multiplier is not None:
        pipeline.set_candidate_multiplier(candidate_multiplier)

    results: dict[str, dict[str, Any]] = {}
    effective_min_score = min_score
    try:
        for name in names:
            reranker = _build_reranker(name, cross_encoder_model, device)
            pipeline.set_reranker(reranker)
            memory_before = snapshot_memory()
            evaluation = evaluate(
                pipeline,
                fixture_path,
                top_k=top_k,
                min_score=min_score,
                passage_overlap=passage_overlap,
            )
            memory_after = snapshot_memory()
            if evaluation["min_score"] is not None:
                effective_min_score = evaluation["min_score"]

            latencies = [
                query["latency_ms"] for query in evaluation["per_query"]
            ]
            warm_latencies = latencies[1:]
            results[name] = {
                "reranker_type": name,
                "reranker_model": getattr(reranker, "model_name", None),
                "document_metrics": evaluation["document_metrics"],
                "passage_metrics": evaluation["passage_metrics"],
                "passage_labeled_queries": evaluation["passage_labeled_queries"],
                "abstention_metrics": evaluation["abstention_metrics"],
                "latency_ms": evaluation["latency_ms"],
                "first_query_latency_ms": latencies[0] if latencies else None,
                "warm_latency_ms": _latency_stats(warm_latencies),
                "memory": memory_delta(memory_before, memory_after),
                "failure_count": len(evaluation["failures"]),
                "failures": evaluation["failures"],
                "per_query": evaluation["per_query"],
            }
    finally:
        pipeline.set_reranker(original_reranker)
        pipeline.set_candidate_multiplier(original_multiplier)

    for name, result in results.items():
        if name != "dense" and "dense" in results:
            result["delta_vs_dense"] = _deltas_vs_dense(result, results["dense"])

    status = pipeline.status()
    return {
        "run_date": _datetime.date.today().isoformat(),
        "platform": platform.platform(),
        "fixture": str(fixture_path),
        "top_k": top_k,
        "min_score": effective_min_score,
        "passage_overlap": passage_overlap,
        "candidate_multiplier": effective_multiplier,
        "rerankers": names,
        "cross_encoder_model": cross_encoder_model,
        "pipeline": {
            "embedding_model": status.get("embedding_model"),
            "collection": status.get("collection"),
            "chunk_size": status.get("chunk_size"),
            "chunk_overlap": status.get("chunk_overlap"),
        },
        "best_by": {
            "passage_recall": _best_by(results, "passage_metrics", "recall_at_k"),
            "passage_ndcg": _best_by(results, "passage_metrics", "ndcg_at_k"),
            "document_ndcg": _best_by(results, "document_metrics", "ndcg_at_k"),
            "abstention_accuracy": _best_by(
                results, "abstention_metrics", "abstention_accuracy"
            ),
        },
        "results": results,
    }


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


def _format(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    """Render a comparison result as a report suitable for review."""
    first_result = result["results"][result["rerankers"][0]]
    first_abstention = first_result["abstention_metrics"]
    lines = [
        "# Retrieval comparison",
        "",
        f"Run date: {result['run_date']}.",
        "",
        "## Setup",
        "",
        f"- Fixture: `{result['fixture']}`",
        f"- Queries: {first_abstention['answerable_queries']} answerable plus "
        f"{first_abstention['unanswerable_queries']} unanswerable",
        f"- Passage-labeled queries: {first_result['passage_labeled_queries']}",
        f"- Top-k: {result['top_k']}",
        f"- Minimum dense score: {result['min_score'] if result['min_score'] is not None else 'none'}",
        f"- Passage overlap threshold: {result['passage_overlap']}",
        f"- Candidate multiplier: {result['candidate_multiplier']}",
        f"- Rerankers: {', '.join(result['rerankers'])}",
        f"- CrossEncoder: `{result['cross_encoder_model']}`",
        f"- Platform: {result['platform']}",
        "",
        "## Results",
        "",
        "| Configuration | Doc P@k | Doc R@k | Doc MRR | Doc nDCG@k | Passage P@k | Passage R@k | Passage MRR | Passage nDCG@k | Abstention acc. | Mean latency | p95 latency | RSS delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name in result["rerankers"]:
        item = result["results"][name]
        doc = item["document_metrics"]
        passage = item["passage_metrics"] or {}
        abstain = item["abstention_metrics"]
        latency = item["latency_ms"]
        memory = item["memory"]
        lines.append(
            "| {name} | {dp} | {dr} | {dm} | {dn} | {pp} | {pr} | {pm} | {pn} | {aa} | {mean} | {p95} | {rss} |".format(
                name=name,
                dp=_format(doc.get("precision_at_k")),
                dr=_format(doc.get("recall_at_k")),
                dm=_format(doc.get("mrr")),
                dn=_format(doc.get("ndcg_at_k")),
                pp=_format(passage.get("precision_at_k")),
                pr=_format(passage.get("recall_at_k")),
                pm=_format(passage.get("mrr")),
                pn=_format(passage.get("ndcg_at_k")),
                aa=_format(abstain.get("abstention_accuracy")),
                mean=_format(latency.get("mean_ms"), 1),
                p95=_format(latency.get("p95_ms"), 1),
                rss=_format(memory.get("rss_delta_mb"), 1),
            )
        )

    lines.extend(
        [
            "",
            "Latency is wall-clock time per query and includes query embedding and retrieval.",
            "`first_query_latency_ms` in the JSON records cold start, including model loading and",
            "any first-run model download. RSS delta is an approximate process working-set change",
            "and is not an isolated per-model measurement. The first configuration includes the",
            "embedding model's memory; later deltas are incremental.",
            "",
            "## Failure inspection",
            "",
        ]
    )
    for name in result["rerankers"]:
        item = result["results"][name]
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- Failures: {item['failure_count']}")
        if item["abstention_metrics"]["unanswerable_queries"]:
            lines.append(
                "- Answerable retrieval rate: "
                f"{_format(item['abstention_metrics']['answerable_retrieval_rate'])}; "
                "unanswerable abstention rate: "
                f"{_format(item['abstention_metrics']['unanswerable_abstention_rate'])}"
            )
        for failure in item["failures"][:10]:
            lines.append(
                f"- `{failure['id']}` ({failure['type']}): {', '.join(failure['reasons'])}"
            )
        if len(item["failures"]) > 10:
            lines.append(f"- ... {len(item['failures']) - 10} more in JSON output")
        lines.append("")

    lines.extend(
        [
            "## Notes",
            "",
            "- These are retrieval metrics only. They do not measure answer correctness or faithfulness.",
            "- A reranker should be selected from target-corpus evidence, including missed passages,",
            "  accepted unanswerable queries, latency, and memory, not from one aggregate score.",
            "- Compare with the same embedding model, index, chunking, filters, candidate count, and top-k.",
            "",
        ]
    )
    return "\n".join(lines)
