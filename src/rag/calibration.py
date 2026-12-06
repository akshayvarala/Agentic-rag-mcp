"""Threshold calibration for retrieval abstention.

The acceptance gate uses the best dense cosine similarity before reranking.
This module measures how well that score separates answerable queries from
queries whose evidence is absent from the index. It reports a candidate
threshold; it does not edit configuration or claim that a threshold transfers
to a different embedding model or collection.
"""

from pathlib import Path
from typing import Any

from rag.evaluation import load_fixture


def _roc_auc(positive_scores: list[float], negative_scores: list[float]) -> float | None:
    if not positive_scores or not negative_scores:
        return None
    wins = 0.0
    for positive in positive_scores:
        for negative in negative_scores:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return round(wins / (len(positive_scores) * len(negative_scores)), 4)


def _threshold_candidates(scores: list[float]) -> list[float]:
    unique = sorted(set(scores))
    candidates = set(unique)
    for lower, upper in zip(unique, unique[1:]):
        candidates.add((lower + upper) / 2.0)
    candidates.add(unique[0] - 1e-9)
    candidates.add(unique[-1] + 1e-9)
    if unique[0] <= 0.0 <= unique[-1]:
        candidates.add(0.0)
    return sorted(candidates)


def _threshold_metrics(
    answerable_scores: list[float],
    unanswerable_scores: list[float],
    threshold: float,
) -> dict[str, float | int]:
    true_positive = sum(score >= threshold for score in answerable_scores)
    false_negative = len(answerable_scores) - true_positive
    true_negative = sum(score < threshold for score in unanswerable_scores)
    false_positive = len(unanswerable_scores) - true_negative

    answerable_rate = true_positive / len(answerable_scores)
    abstention_rate = true_negative / len(unanswerable_scores)
    balanced_accuracy = (answerable_rate + abstention_rate) / 2.0
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = answerable_rate
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = len(answerable_scores) + len(unanswerable_scores)
    accuracy = (true_positive + true_negative) / total if total else 0.0

    return {
        "threshold": threshold,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "answerable_retrieval_rate": round(answerable_rate, 4),
        "unanswerable_abstention_rate": round(abstention_rate, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def calibrate_threshold(
    pipeline: Any,
    fixture_path: Path | str,
    top_k: int = 10,
) -> dict[str, Any]:
    """Measure threshold behavior on answerable and unanswerable queries.

    The pipeline should have the same embedding model and index as production.
    Reranking does not affect the dense score used for the gate.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    fixture = load_fixture(Path(fixture_path))
    answerable = [entry for entry in fixture["queries"] if entry["answerable"]]
    unanswerable = [entry for entry in fixture["queries"] if not entry["answerable"]]
    if not answerable or not unanswerable:
        raise ValueError(
            "Threshold calibration needs both answerable and unanswerable queries"
        )

    per_query: list[dict[str, Any]] = []
    for entry in fixture["queries"]:
        result = pipeline.search(entry["query"], top_k=top_k, min_score=None)
        top_score = result.get("top_score")
        if top_score is None:
            # No candidate at all. Cosine similarity is at most 1.0, so a
            # sentinel below any real score keeps calibration well-defined.
            top_score = -1.0
        per_query.append(
            {
                "id": entry["id"],
                "query": entry["query"],
                "answerable": entry["answerable"],
                "top_score": float(top_score),
                "status": result.get("status"),
            }
        )

    answerable_scores = [q["top_score"] for q in per_query if q["answerable"]]
    unanswerable_scores = [q["top_score"] for q in per_query if not q["answerable"]]
    candidates = _threshold_candidates(answerable_scores + unanswerable_scores)

    sweep: list[dict[str, Any]] = []
    for threshold in candidates:
        sweep.append(_threshold_metrics(answerable_scores, unanswerable_scores, threshold))

    best_balanced = max(item["balanced_accuracy"] for item in sweep)
    best_f1 = max(item["f1"] for item in sweep)
    plateau_indices = [
        index
        for index, item in enumerate(sweep)
        if item["balanced_accuracy"] == best_balanced and item["f1"] == best_f1
    ]
    if not plateau_indices:
        plateau_indices = [
            index
            for index, item in enumerate(sweep)
            if item["balanced_accuracy"] == best_balanced
        ]

    # Group adjacent thresholds so the midpoint stays inside one operating
    # region. Two equal-scoring regions separated by a worse region must not be
    # bridged by a midpoint that has different behavior.
    runs: list[list[int]] = []
    for index in plateau_indices:
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    longest = max(
        runs,
        key=lambda run: sweep[run[-1]]["threshold"] - sweep[run[0]]["threshold"],
    )
    lower = sweep[longest[0]]["threshold"]
    upper = sweep[longest[-1]]["threshold"]
    recommended_threshold = round((lower + upper) / 2.0, 6)
    recommended = _threshold_metrics(
        answerable_scores, unanswerable_scores, recommended_threshold
    )
    roc_auc = _roc_auc(answerable_scores, unanswerable_scores)

    return {
        "top_k": top_k,
        "queries_evaluated": len(per_query),
        "answerable_queries": len(answerable),
        "unanswerable_queries": len(unanswerable),
        "score_type": "dense_cosine_similarity_before_reranking",
        "roc_auc": roc_auc,
        "recommended_min_score": recommended["threshold"],
        "recommended_metrics": recommended,
        "threshold_plateau": len(plateau_indices),
        "sweep": sweep,
        "per_query": per_query,
    }


def format_calibration_summary(result: dict[str, Any]) -> str:
    """Return a short human-readable calibration summary."""
    auc = result["roc_auc"]
    lines = [
        f"Queries: {result['queries_evaluated']} "
        f"({result['answerable_queries']} answerable, {result['unanswerable_queries']} unanswerable)",
        f"ROC AUC: {auc if auc is not None else 'n/a'}",
        f"Recommended min_score: {result['recommended_min_score']}",
        "At that threshold: "
        f"answerable retrieval {result['recommended_metrics']['answerable_retrieval_rate']:.2%}, "
        f"unanswerable abstention {result['recommended_metrics']['unanswerable_abstention_rate']:.2%}, "
        f"balanced accuracy {result['recommended_metrics']['balanced_accuracy']:.2%}",
    ]
    if auc is not None and auc < 0.7:
        lines.append(
            "Warning: the score distributions overlap substantially; a fixed "
            "threshold is unlikely to separate answerable from unanswerable queries."
        )
    return "\n".join(lines)
