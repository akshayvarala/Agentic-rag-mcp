"""CLI entry point for the RAG system."""

import argparse
import json
import sys
from pathlib import Path

from rag.config import get_settings
from rag.converters.markitdown import MarkItDownConverter
from rag.chunking.chunker import TextChunker
from rag.embeddings.registry import load_provider
from rag.logging import get_logger, setup_logging
from rag.pipeline import RAGPipeline
from rag.vectorstore.qdrant_local import QdrantLocalStore

log = get_logger("cli")


def build_pipeline() -> RAGPipeline:
    settings = get_settings()

    converter = MarkItDownConverter()
    chunker = TextChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

    embedding_provider = load_provider(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        model_path=settings.embedding_model_path,
        batch_size=settings.embedding_batch_size,
    )

    vector_store = QdrantLocalStore(path=settings.qdrant_path, collection=settings.qdrant_collection)

    return RAGPipeline(
        converter=converter,
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        settings=settings,
    )


def _write_json(path: str | None, result: object) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


def _apply_gates(result: dict, gate_specs: list[str]) -> bool:
    from rag.gates import check_gates

    if not gate_specs:
        return True
    report = check_gates(result, gate_specs)
    result["gates"] = report
    return bool(report["passed"])


def _finish(result: dict, args: argparse.Namespace) -> None:
    gates_passed = _apply_gates(result, getattr(args, "gate", []) or [])
    _write_json(getattr(args, "output", None), result)
    print(json.dumps(result, indent=2, default=str))
    if not gates_passed:
        print("Quality gate failed", file=sys.stderr)
        sys.exit(2)


def cmd_ingest(args: argparse.Namespace) -> None:
    pipeline = build_pipeline()
    input_path = Path(args.path)
    result = pipeline.ingest(input_path)
    print(json.dumps(result, indent=2))


def cmd_search(args: argparse.Namespace) -> None:
    pipeline = build_pipeline()
    filters = {}
    if args.document_id:
        filters["source_document"] = args.document_id
    if args.file_type:
        filters["file_type"] = args.file_type

    if args.no_rerank:
        pipeline.set_reranker(None)

    result = pipeline.search(
        args.query,
        top_k=args.top_k,
        filters=filters or None,
        min_score=args.min_score,
    )
    print(json.dumps(result, indent=2, default=str))


def cmd_get_chunk(args: argparse.Namespace) -> None:
    pipeline = build_pipeline()
    result = pipeline.get_chunk(args.chunk_id)
    if result:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"Chunk not found: {args.chunk_id}", file=sys.stderr)
        sys.exit(1)


def cmd_status(args: argparse.Namespace) -> None:
    pipeline = build_pipeline()
    result = pipeline.status()
    print(json.dumps(result, indent=2, default=str))


def cmd_evaluate(args: argparse.Namespace) -> None:
    from rag.evaluation import evaluate

    pipeline = build_pipeline()
    if args.no_rerank:
        pipeline.set_reranker(None)

    result = evaluate(
        pipeline,
        Path(args.fixture),
        top_k=args.top_k,
        min_score=args.min_score,
        passage_overlap=args.passage_overlap,
    )
    _finish(result, args)


def cmd_evaluate_agent(args: argparse.Namespace) -> None:
    from rag.agent_evaluation import evaluate_agent_trace

    result = evaluate_agent_trace(Path(args.trace))
    _finish(result, args)


def cmd_calibrate(args: argparse.Namespace) -> None:
    from rag.calibration import calibrate_threshold, format_calibration_summary

    pipeline = build_pipeline()
    # The gate uses dense similarity before reranking; skip reranking work here.
    pipeline.set_reranker(None)

    result = calibrate_threshold(pipeline, Path(args.fixture), top_k=args.top_k)
    _write_json(args.output, result)
    print(json.dumps(result, indent=2, default=str))
    print(format_calibration_summary(result), file=sys.stderr)


def cmd_compare(args: argparse.Namespace) -> None:
    from rag.benchmark import compare_rerankers, render_markdown

    rerankers = [name.strip() for name in args.rerankers.split(",") if name.strip()]
    unknown = set(rerankers) - {"dense", "keyword", "cross_encoder"}
    if unknown:
        raise SystemExit(f"Unknown reranker(s): {', '.join(sorted(unknown))}")

    pipeline = build_pipeline()
    result = compare_rerankers(
        pipeline,
        Path(args.fixture),
        top_k=args.top_k,
        min_score=args.min_score,
        passage_overlap=args.passage_overlap,
        rerankers=rerankers,
        cross_encoder_model=args.cross_encoder_model,
        device=args.device,
        candidate_multiplier=args.candidates,
    )
    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render_markdown(result), encoding="utf-8")
    _finish(result, args)


def cmd_validate_fixture(args: argparse.Namespace) -> None:
    from rag.fixture_validation import validate_fixture

    result = validate_fixture(Path(args.fixture), args.documents_dir)
    print(json.dumps(result, indent=2, default=str))
    if not result["valid"]:
        sys.exit(1)


def cmd_models(args: argparse.Namespace) -> None:
    from rag.model_downloader import list_available_models

    models = list_available_models()
    print(json.dumps(models, indent=2))


def cmd_serve(args: argparse.Namespace) -> None:
    from rag.mcp.security import validate_path
    from rag.mcp.server import start_server
    from rag.mcp.tools import RAGTools

    settings = get_settings()
    setup_logging(settings.log_level)

    pipeline = build_pipeline()
    tools = RAGTools(pipeline, settings.allowed_input_dir)

    print(f"Starting MCP server on {settings.mcp_host}:{settings.mcp_port}", file=sys.stderr)
    start_server(pipeline, tools)


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Local RAG retrieval engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_ingest = subparsers.add_parser("ingest", help="Ingest a document")
    p_ingest.add_argument("path", help="Path to document (absolute or relative to allowed input dir)")
    p_ingest.set_defaults(func=cmd_ingest)

    p_search = subparsers.add_parser("search", help="Search for relevant chunks")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5)")
    p_search.add_argument("--document-id", help="Filter by document ID")
    p_search.add_argument("--file-type", help="Filter by file type")
    p_search.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Dense cosine-similarity floor; below it the search abstains",
    )
    p_search.add_argument("--no-rerank", action="store_true", help="Disable reranking for this search")
    p_search.set_defaults(func=cmd_search)

    p_get_chunk = subparsers.add_parser("get-chunk", help="Get a specific chunk")
    p_get_chunk.add_argument("chunk_id", help="Chunk ID")
    p_get_chunk.set_defaults(func=cmd_get_chunk)

    p_status = subparsers.add_parser("status", help="Show system status")
    p_status.set_defaults(func=cmd_status)

    p_models = subparsers.add_parser("models", help="List available embedding models")
    p_models.set_defaults(func=cmd_models)

    p_eval = subparsers.add_parser("evaluate", help="Evaluate retrieval against a fixture")
    p_eval.add_argument("fixture", help="Path to JSON fixture (see evaluation module docstring)")
    p_eval.add_argument("--top-k", type=int, default=5, help="Number of results to evaluate (default: 5)")
    p_eval.add_argument("--min-score", type=float, default=None, help="Dense cosine-similarity floor")
    p_eval.add_argument(
        "--passage-overlap",
        type=float,
        default=0.5,
        help="Fraction of a labeled passage a chunk must cover (default: 0.5)",
    )
    p_eval.add_argument(
        "--gate",
        action="append",
        default=[],
        metavar="METRIC>=VALUE",
        help="Fail with exit code 2 when a metric gate fails; repeat for multiple gates",
    )
    p_eval.add_argument("--output", help="Write the full JSON result to this path")
    p_eval.add_argument("--no-rerank", action="store_true", help="Disable reranking for this evaluation")
    p_eval.set_defaults(func=cmd_evaluate)

    p_agent_eval = subparsers.add_parser(
        "evaluate-agent",
        help="Evaluate harness MCP decisions and annotated answer grounding from a JSON trace",
    )
    p_agent_eval.add_argument("trace", help="Path to a JSON trace with human-reviewed labels")
    p_agent_eval.add_argument(
        "--gate",
        action="append",
        default=[],
        metavar="METRIC>=VALUE",
        help="Fail with exit code 2 when a metric gate fails; repeat for multiple gates",
    )
    p_agent_eval.add_argument("--output", help="Write the full JSON result to this path")
    p_agent_eval.set_defaults(func=cmd_evaluate_agent)

    p_calibrate = subparsers.add_parser(
        "calibrate-threshold",
        help="Measure a dense-score threshold for answerable versus unanswerable queries",
    )
    p_calibrate.add_argument("fixture", help="Fixture containing answerable and unanswerable queries")
    p_calibrate.add_argument("--top-k", type=int, default=5, help="Number of candidates to inspect (default: 5)")
    p_calibrate.add_argument("--output", help="Write the full JSON result to this path")
    p_calibrate.set_defaults(func=cmd_calibrate)

    p_compare = subparsers.add_parser(
        "compare",
        help="Compare dense, keyword, and CrossEncoder retrieval on one fixture and index",
    )
    p_compare.add_argument("fixture", help="Path to a JSON query fixture")
    p_compare.add_argument("--top-k", type=int, default=5, help="Number of results for each configuration")
    p_compare.add_argument("--min-score", type=float, default=None, help="Dense cosine-similarity floor")
    p_compare.add_argument(
        "--passage-overlap",
        type=float,
        default=0.5,
        help="Fraction of a labeled passage a chunk must cover (default: 0.5)",
    )
    p_compare.add_argument(
        "--rerankers",
        default="dense,keyword,cross_encoder",
        help="Comma-separated configurations to run",
    )
    p_compare.add_argument(
        "--cross-encoder-model",
        default="cross-encoder/ms-marco-MiniLM-L6-v2",
        help="Sentence Transformers CrossEncoder model",
    )
    p_compare.add_argument("--device", default=None, help="CrossEncoder device (cpu, cuda, mps)")
    p_compare.add_argument("--candidates", type=int, default=None, help="Candidate multiplier")
    p_compare.add_argument("--report", help="Write a Markdown report to this path")
    p_compare.add_argument("--output", help="Write the full JSON result to this path")
    p_compare.add_argument(
        "--gate",
        action="append",
        default=[],
        metavar="METRIC>=VALUE",
        help="Fail with exit code 2 when a metric gate fails; repeat for multiple gates",
    )
    p_compare.set_defaults(func=cmd_compare)

    p_validate = subparsers.add_parser(
        "validate-fixture",
        help="Validate fixture labels, and span/quote alignment against normalized documents",
    )
    p_validate.add_argument("fixture", help="Path to a JSON query fixture")
    p_validate.add_argument(
        "--documents-dir",
        default=None,
        help="Directory containing the normalized Markdown documents referenced by labels",
    )
    p_validate.set_defaults(func=cmd_validate_fixture)

    p_serve = subparsers.add_parser("serve", help="Start MCP server")
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    setup_logging()
    args.func(args)


if __name__ == "__main__":
    main()
