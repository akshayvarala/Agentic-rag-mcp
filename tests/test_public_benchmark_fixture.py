"""Regression checks for the checked-in public benchmark fixture."""

from pathlib import Path

from rag.fixture_validation import validate_fixture

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "examples" / "public-doc-benchmark"


def test_public_benchmark_fixture_matches_source_documents():
    result = validate_fixture(
        BENCHMARK_DIR / "retrieval_fixture.json",
        BENCHMARK_DIR,
    )

    assert result["valid"] is True, result["errors"]
    assert result["summary"]["queries"] == 22
    assert result["summary"]["answerable_queries"] == 18
    assert result["summary"]["unanswerable_queries"] == 4
    assert result["summary"]["passage_labels"] == 20
    assert result["summary"]["documents_checked"] == 5
