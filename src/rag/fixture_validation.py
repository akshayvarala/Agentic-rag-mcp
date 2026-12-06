"""Validation helpers for retrieval fixtures used on a target corpus.

Build the fixture against the normalized Markdown that ingestion actually
chunks. A label is more useful when its span contains the quoted evidence and
its ``why`` field explains why that evidence answers the query.
"""

from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from rag.evaluation import load_fixture


def _is_absolute(value: str) -> bool:
    return (
        Path(value).is_absolute()
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
    )


def _resolve_document(documents_dir: Path, document: str) -> Path:
    if _is_absolute(document):
        raise ValueError("document path must be relative")
    normalized = document.replace("\\", "/")
    if ".." in normalized.split("/"):
        raise ValueError("document path must not contain '..'")
    root = documents_dir.resolve()
    resolved = (root / document).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("document path escapes the documents directory") from exc
    return resolved


def validate_fixture(
    fixture_path: Path | str,
    documents_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Validate schema, labels, and optionally span/quote alignment.

    ``documents_dir`` should contain the same normalized Markdown files that
    were ingested. Without it, only the fixture schema is checked.
    """
    fixture = load_fixture(Path(fixture_path))
    errors: list[str] = []
    warnings: list[str] = []
    category_counts: dict[str, int] = {}
    answerable_queries = 0
    unanswerable_queries = 0
    passage_labels = 0
    checked_documents: set[str] = set()
    document_text: dict[str, str] = {}
    root = Path(documents_dir).resolve() if documents_dir is not None else None

    for entry in fixture["queries"]:
        category = entry["category"]
        category_counts[category] = category_counts.get(category, 0) + 1
        if entry["answerable"]:
            answerable_queries += 1
        else:
            unanswerable_queries += 1
            if not entry.get("why_unanswerable"):
                warnings.append(
                    f"{entry['id']}: unanswerable query has no why_unanswerable note"
                )

        for passage_index, passage in enumerate(entry["relevant_passages"]):
            passage_labels += 1
            prefix = f"{entry['id']} passage #{passage_index}"
            if not passage.get("why"):
                errors.append(f"{prefix}: missing 'why' explanation")
            if passage["document"].strip().lower() not in {
                document.strip().lower() for document in entry["relevant_documents"]
            }:
                warnings.append(
                    f"{prefix}: document {passage['document']!r} is not listed in "
                    "relevant_documents"
                )

            if root is None:
                continue

            document = passage["document"]
            label_file = passage.get("normalized_document") or document
            try:
                resolved = _resolve_document(root, label_file)
            except ValueError as exc:
                errors.append(f"{prefix}: {exc}: {label_file}")
                continue
            if not resolved.exists() or not resolved.is_file():
                errors.append(f"{prefix}: document not found: {label_file}")
                continue

            checked_documents.add(label_file)
            if label_file not in document_text:
                try:
                    document_text[label_file] = resolved.read_text(encoding="utf-8")
                except OSError as exc:
                    errors.append(f"{prefix}: cannot read {label_file}: {exc}")
                    continue
            text = document_text[label_file]

            start = passage.get("start_char")
            end = passage.get("end_char")
            if start is None or end is None:
                warnings.append(
                    f"{prefix}: chunk_id-only labels are not portable across re-ingestion"
                )
                continue
            if start < 0 or end > len(text) or end <= start:
                errors.append(
                    f"{prefix}: span [{start}, {end}) is outside the document "
                    f"length {len(text)}"
                )
                continue

            span_text = text[start:end]
            quote = passage.get("quote")
            if quote:
                if quote.strip() not in span_text:
                    errors.append(
                        f"{prefix}: quote is not contained in the labeled span "
                        f"[{start}, {end})"
                    )
            else:
                warnings.append(f"{prefix}: no quote supplied to verify the span")

    summary = {
        "queries": len(fixture["queries"]),
        "answerable_queries": answerable_queries,
        "unanswerable_queries": unanswerable_queries,
        "passage_labels": passage_labels,
        "categories": dict(sorted(category_counts.items())),
        "documents_checked": len(checked_documents),
        "schema_version": fixture["schema_version"],
    }
    return {
        "valid": not errors,
        "summary": summary,
        "errors": errors,
        "warnings": warnings,
    }
