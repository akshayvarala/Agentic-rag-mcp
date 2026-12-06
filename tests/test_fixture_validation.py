"""Tests for target-corpus fixture validation."""

import json

from rag.fixture_validation import validate_fixture


def _write(tmp_path, query, document_text="This is the supporting answer."):
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "doc.md").write_text(document_text, encoding="utf-8")
    start = document_text.index("supporting answer")
    fixture = {
        "schema_version": 2,
        "queries": [
            {
                "id": "q1",
                "query": query,
                "relevant_documents": ["doc.md"],
                "relevant_passages": [
                    {
                        "document": "doc.md",
                        "start_char": start,
                        "end_char": start + len("supporting answer"),
                        "quote": "supporting answer",
                        "why": "This span states the answer.",
                    }
                ],
            }
        ],
    }
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")
    return path, docs


def test_valid_fixture_with_spans(tmp_path):
    fixture, docs = _write(tmp_path, "What is the answer?")
    result = validate_fixture(fixture, docs)
    assert result["valid"] is True
    assert result["errors"] == []
    assert result["summary"]["queries"] == 1
    assert result["summary"]["documents_checked"] == 1


def test_quote_must_be_inside_span(tmp_path):
    fixture, docs = _write(tmp_path, "What is the answer?")
    data = json.loads(fixture.read_text(encoding="utf-8"))
    data["queries"][0]["relevant_passages"][0]["quote"] = "not in the span"
    fixture.write_text(json.dumps(data), encoding="utf-8")

    result = validate_fixture(fixture, docs)
    assert result["valid"] is False
    assert any("quote is not contained" in error for error in result["errors"])


def test_span_outside_document(tmp_path):
    fixture, docs = _write(tmp_path, "What is the answer?")
    data = json.loads(fixture.read_text(encoding="utf-8"))
    data["queries"][0]["relevant_passages"][0]["end_char"] = 10000
    fixture.write_text(json.dumps(data), encoding="utf-8")

    result = validate_fixture(fixture, docs)
    assert result["valid"] is False
    assert any("outside the document length" in error for error in result["errors"])


def test_missing_why_is_an_error(tmp_path):
    fixture, docs = _write(tmp_path, "What is the answer?")
    data = json.loads(fixture.read_text(encoding="utf-8"))
    del data["queries"][0]["relevant_passages"][0]["why"]
    fixture.write_text(json.dumps(data), encoding="utf-8")

    result = validate_fixture(fixture, docs)
    assert result["valid"] is False
    assert any("missing 'why'" in error for error in result["errors"])


def test_unanswerable_without_note_warns(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    fixture = tmp_path / "fixture.json"
    fixture.write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "id": "u1",
                        "query": "absent question",
                        "answerable": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result = validate_fixture(fixture, docs)
    assert result["valid"] is True
    assert result["summary"]["unanswerable_queries"] == 1
    assert result["warnings"]


def test_document_path_cannot_escape_directory(tmp_path):
    fixture, docs = _write(tmp_path, "What is the answer?")
    data = json.loads(fixture.read_text(encoding="utf-8"))
    data["queries"][0]["relevant_passages"][0]["document"] = "../secret.md"
    fixture.write_text(json.dumps(data), encoding="utf-8")

    result = validate_fixture(fixture, docs)
    assert result["valid"] is False
    assert any("must not contain '..'" in error for error in result["errors"])
