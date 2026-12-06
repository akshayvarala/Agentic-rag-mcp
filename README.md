# Agentic-RAG-MCP

Local-first RAG **retrieval engine** built as a plugin for agentic environments via the [Model Context Protocol (MCP)](https://modelcontextprotocol.io).

> **The agent's own model handles generation.** This server retrieves relevant context — the agent reasons and answers. No redundant LLM loaded by the plugin.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-2.x-green.svg)](https://modelcontextprotocol.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-124%20passing-brightgreen.svg)](#testing)

## Why

Agentic coding tools (opencode, Claude Desktop, Hermes, pi, …) are great at reasoning but have no memory of *your* documents. Agentic-RAG-MCP fills that gap:

- **Ingest** PDFs, DOCX, code, notes → normalized Markdown → chunks → embeddings → local vector DB
- **Search** via MCP tools with metadata filtering — the agent grounds answers in your data
- **Inspect** exact evidence with `rag.get_chunk` before answering

Everything runs locally. No cloud APIs, no data leaves your machine.

## Features

| Area | Details |
|------|---------|
| **MCP-native** | 6 tools + 3 resources, works with opencode, Claude Desktop, any MCP client |
| **Instruction-aware embeddings** | Qwen3-Embedding with separate document/query prefixes |
| **Local vector DB** | Qdrant in-process/file persistence, cosine similarity |
| **Sandboxed ingestion** | Relative paths only; rejects absolute paths, `..`, null bytes |
| **Metadata filtering** | Filter search by `source_document`, `file_type`, `source_file` |
| **Reranking** | Keyword heuristic by default; optional local CrossEncoder model; fetches top-k × candidates |
| **Abstention** | Optional dense-score floor returns an explicit empty result when evidence is too weak |
| **Reproducible ingestion** | Deterministic chunk IDs and replacement of stale document chunks |
| **Accuracy evaluation** | Document and passage metrics, unanswerable queries, threshold calibration, reranker comparison, and harness-trace evaluation |
| **Regression gates** | CLI metric gates fail with exit code 2 for retrieval, latency, tool-use, and answer metrics |
| **ABC everywhere** | Converter, chunker, embeddings, vector store, reranker, LLM all swappable |

## Quick Start

```bash
git clone https://github.com/akshayvarala/Agentic-rag-mcp.git
cd Agentic-rag-mcp
pip install -e ".[gguf]"
cp .env.example .env   # edit model paths
```

```bash
python -m rag.cli status
python -m rag.cli ingest notes.pdf
python -m rag.cli search "what is retrieval augmented generation?"
python -m rag.cli serve   # start MCP server (stdio)
```

## MCP Integration

### opencode

`~/.config/opencode/opencode.jsonc`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "rag": {
      "type": "local",
      "command": ["python", "-m", "rag.cli", "serve"],
      "cwd": "/path/to/Agentic-rag-mcp",
      "environment": { "PYTHONPATH": "/path/to/Agentic-rag-mcp/src" },
      "enabled": true
    }
  }
}
```

### Claude Desktop

`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "rag": {
      "command": "python",
      "args": ["-m", "rag.cli", "serve"],
      "cwd": "/path/to/Agentic-rag-mcp",
      "env": { "PYTHONPATH": "/path/to/Agentic-rag-mcp/src" }
    }
  }
}
```

### Any MCP client (stdio)

```bash
PYTHONPATH=src python -m rag.cli serve
```

## MCP Tools

The harness decides whether document retrieval is needed for each user request. When the
answer does not depend on indexed documents, it can answer directly without calling this
server. When it does need local evidence, it can call `rag.search` and optionally use
`rag.get_chunk` to inspect a returned chunk. This server retrieves evidence; the harness's
model generates the answer. Tool availability does not mean every request should use it.

| Tool | Description |
|------|-------------|
| `rag.search(query, top_k=5, document_id?, file_type?, source?, min_score?)` | **Primary tool.** Returns up to 5 ranked chunks by default; `top_k` is configurable. Results include `status`, `abstained`, `top_score`, and `min_score`; `chunks` is empty below the dense-score floor |
| `rag.evaluate(fixture_path, top_k=5, min_score?)` | Retrieval evaluation with document, passage, and abstention metrics; uses the same default `top_k=5` |
| `rag.ingest(relative_path)` | Convert → chunk → embed → store. Sandboxed to `ALLOWED_INPUT_DIR` |
| `rag.get_chunk(chunk_id)` | Full chunk text + metadata for evidence inspection |
| `rag.status()` | Models, collection stats, config |
| `rag.delete(document_id)` | Remove a document from the index |

Resources: `rag://config`, `rag://models`, `rag://stats`.

## Configuration

`.env` (see `.env.example`, prefixed with `RAG_`):

```env
# Embeddings — pick ONE provider
RAG_EMBEDDING_PROVIDER=auto
RAG_EMBEDDING_MODEL=all-MiniLM-L6-v2
# RAG_EMBEDDING_MODEL_PATH=/path/to/model.gguf   # gguf provider only

# Optional API keys (for openai / cohere providers)
OPENAI_API_KEY=sk-...
COHERE_API_KEY=...

# Reranking
RAG_ENABLE_RERANKING=true
RAG_RERANKER_TYPE=keyword
RAG_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2
RAG_RERANKER_CANDIDATES=3

# Optional dense-score floor for abstention (calibrate before setting)
# RAG_RETRIEVAL_MIN_SCORE=0.47

# Vector store
RAG_QDRANT_PATH=./data/qdrant
RAG_QDRANT_COLLECTION=rag_documents

# Pipeline
RAG_DATA_DIR=./data
RAG_ALLOWED_INPUT_DIR=./data/original
RAG_CHUNK_SIZE=1024
RAG_CHUNK_OVERLAP=128

# MCP server
RAG_MCP_HOST=127.0.0.1
RAG_MCP_PORT=3000
LOG_LEVEL=INFO
```

Embedding providers (`RAG_EMBEDDING_PROVIDER`): `auto` (default — picks the best available),
`gguf` (GGUF via llama-cpp), `st` (SentenceTransformers), `openai`, `cohere`.

## Accuracy evaluation

Retrieval quality is measured against a JSON fixture. Version 2 fixtures label document-level
relevance, supporting passage spans, and unanswerable queries:

```json
{
  "schema_version": 2,
  "queries": [
    {
      "id": "q1",
      "query": "What is the return window?",
      "category": "fact_lookup",
      "answerable": true,
      "relevant_documents": ["policy.pdf"],
      "relevant_passages": [
        {
          "document": "policy.pdf",
          "normalized_document": "normalized/policy/policy.md",
          "start_char": 1840,
          "end_char": 1996,
          "quote": "Returns are accepted within 30 days of delivery.",
          "why": "This sentence states the return window asked for by the query."
        }
      ]
    },
    {
      "id": "u1",
      "query": "What is the refund policy for the enterprise plan?",
      "category": "unanswerable",
      "answerable": false,
      "relevant_documents": [],
      "relevant_passages": [],
      "why_unanswerable": "No indexed document describes a refund policy."
    }
  ]
}
```

Spans refer to the normalized Markdown that ingestion chunks, not the original PDF/DOCX bytes.
The `document` value matches `source_document` metadata; `normalized_document` is optional and is
used only to validate span offsets against the Markdown file. Generate offsets from the exact
normalized file that will be ingested: line-ending conversion changes character positions.

A passage may instead identify a chunk with `chunk_id`. Chunk IDs are deterministic for the same
source text, chunk size, overlap, and ID scheme, but they change when any of those change. Prefer
character spans for labels that should survive re-chunking; `validate-fixture` warns about
chunk-ID-only labels when a documents directory is supplied. Version 1 fixtures with only
`relevant_documents` remain supported.

Validate labels, span bounds, quote containment, and `why` explanations:

```bash
python -m rag.cli validate-fixture fixture.json --documents-dir /path/to/normalized
```

Run retrieval evaluation from the CLI:

```bash
python -m rag.cli evaluate fixture.json --top-k 5 --no-rerank
python -m rag.cli evaluate fixture.json --top-k 5 --min-score 0.47
```

The report includes:

- **Document metrics** — precision@k, recall@k, MRR, and nDCG@k over distinct `source_document`
  values.
- **Passage metrics** — precision@k, recall@k, MRR, and nDCG@k over labeled passages. A chunk
  supports a passage when it covers at least `--passage-overlap` (default 0.5) of the labeled
  span. nDCG credits each newly covered passage at the rank of the first supporting chunk, so
  a chunk that covers several passages can still reach the ideal.
- **Abstention metrics** — answerable retrieval rate, unanswerable abstention rate, overall
  accuracy, and separate false-positive and false-negative lists.
- **Failure inspection** — missing documents, missing passages, and accepted unanswerable queries.

`rag.search` returns `status` (`ok`, `no_results`, or `below_threshold`), `abstained`,
`top_score`, and `min_score`. The threshold applies to dense cosine similarity before reranking.
It is an acceptance gate, not an answer-confidence score.

### Calibrate an abstention threshold

```bash
python -m rag.cli calibrate-threshold fixture.json --top-k 5 --output calibration.json
```

This sweeps dense-score thresholds over answerable and unanswerable queries and reports ROC AUC,
the recommended floor, and the retrieval/abstention tradeoff. Calibrate on a development split
and verify on held-out queries. If ROC AUC is near 0.5, no threshold separates the classes.

### Compare rerankers on one index

```bash
python -m rag.cli compare fixture.json \
  --top-k 5 --candidates 3 --min-score 0.47 \
  --output comparison.json --report RESULTS.md
```

The comparison runs dense retrieval, keyword reranking, and the CrossEncoder against the same
fixture and collection. It records document and passage metrics, per-query failures, latency
(mean, p50, p95, and cold start), and approximate process memory. The default remains the keyword
reranker until target-corpus held-out results justify a change. CrossEncoder scores are ranking
signals, not calibrated confidence values; the first use downloads the model if it is not cached.

The retrieval APIs and CLI default to **top-k=5**, selected as a precision/recall compromise in an
exploratory 47-query, 14-document sweep. The [large-corpus results](examples/large-corpus-benchmark/RESULTS.md)
show the measured tradeoff and limitations; choose a different `k` explicitly when a use case
prioritizes recall or has a different context budget. This exploratory corpus does not replace
held-out target-corpus evaluation.

### Regression gates

Add gates after recording a stable baseline. Gates fail with exit code 2, and missing or renamed
metrics fail closed:

```bash
python -m rag.cli evaluate fixture.json --top-k 5 --min-score 0.47 \
  --gate passage_metrics.recall_at_k>=0.85 \
  --gate passage_metrics.ndcg_at_k>=0.75 \
  --gate latency_ms.p95_ms<=500
```

The repository includes a small source-linked [public document benchmark](examples/public-doc-benchmark/)
and a [target-corpus evaluation protocol](examples/target-corpus-eval/) with fixture and trace
templates. The public benchmark is a reproducibility check only; it does not predict performance
on another collection. The protocol explains how to build and hold out a representative query
set, calibrate a threshold, compare rerankers, capture harness traces, and set gates.

## Harness and answer evaluation

The MCP server deliberately does not generate answers or decide whether to call itself. To
measure optional tool use and answer grounding, export representative harness runs to JSON and
manually label whether each request needs indexed documents, whether the harness called MCP,
whether each answer claim is supported by the returned context, and whether the answer is
correct against a trusted reference. Then run:

```bash
python -m rag.cli evaluate-agent agent-trace.json \
  --output agent-results.json \
  --gate tool_use.f1>=0.90 \
  --gate answer_grounding.faithfulness>=0.90 \
  --gate answer_correctness.accuracy>=0.80
```

Trace format:

```json
{
  "cases": [
    {
      "id": "trace-001",
      "query": "What is the return window?",
      "expected_tool_use": true,
      "tool_called": true,
      "retrieved_contexts": ["Returns are accepted within 30 days."],
      "answer": "The return window is 30 days.",
      "reference_answer": "Items can be returned within 30 days.",
      "answer_correct": true,
      "claims": [
        {"text": "The return window is 30 days.", "supported_by_context": true}
      ]
    },
    {
      "id": "trace-002",
      "query": "What is 2 + 2?",
      "expected_tool_use": false,
      "tool_called": false,
      "retrieved_contexts": [],
      "answer": "4",
      "reference_answer": "4",
      "answer_correct": true,
      "claims": []
    }
  ]
}
```

The report includes tool-use precision/recall/F1 and accuracy, false-positive and false-negative
case lists, annotated claim faithfulness and unsupported-claim rate for calls that used MCP,
unsupported claim details, correctness accuracy, incorrect cases, and per-case decisions. These
answer metrics depend on the quality of human labels; they are not an automatic model-judge
score. Keep the trace set fixed and report its size with any results.

## Architecture

```
src/rag/
├── config.py          # Pydantic BaseSettings from .env
├── logging.py         # Structured logging (stderr-safe for MCP stdio)
├── errors.py          # RAGError + Conversion/Embedding/VectorStore/Security/Config/LLM/...
├── metadata.py        # Index metadata tracking
├── pipeline.py        # convert → chunk → embed → store → search + abstention
├── cli.py             # ingest / search / evaluate / compare / calibrate / validate / serve
├── converters/        # DocumentConverter ABC + MarkItDown
├── chunking/          # Overlapping text chunker with stable chunk IDs
├── embeddings/        # base + qwen_local + st_local + openai + cohere + registry
├── llm/               # Optional standalone LLM (llama-cpp) — NOT used by agent
├── vectorstore/       # VectorStore ABC + Qdrant local
├── retrieval/         # Retriever + keyword and CrossEncoder rerankers
├── evaluation.py      # Document, passage, and abstention metrics
├── calibration.py     # Dense-score threshold sweep for unanswerable queries
├── benchmark.py       # Reranker comparison, latency/memory, Markdown report
├── fixture_validation.py # Span/quote validation for target-corpus labels
├── gates.py           # Metric gates with exit code 2 on failure
├── resources.py       # Best-effort process memory reporting
├── agent_evaluation.py # Harness tool-use and annotated answer-grounding metrics
├── mcp/               # server (MCP 2.x API) + tools + security
└── agent/             # Thin RAGAgent adapter for harnesses
```

Key design decisions:

1. **On-demand retrieval-only** — the harness can skip MCP for questions that do not need indexed documents; when called, this server returns evidence and leaves generation to the harness.
2. **Instruction-aware embeddings** — `embed_documents()` and `embed_query()` use different prefixes; never treat them identically.
3. **Separate search/inspect** — `rag.search` finds, `rag.get_chunk` reads deeply.
4. **MCP-first** — no REST layer; agents consume tools directly.

## Testing

```bash
PYTHONPATH=src python -m pytest tests/ -q
# 124 passed
```

Covers: chunking (including stable IDs), converters, embeddings, vector store,
retrieval and abstention gates, reranking (wiring + overlap score), accuracy
evaluation (document, passage, unanswerable), threshold calibration, fixture
validation, comparison/reporting, regression gates, agent trace evaluation,
security (traversal/absolute-path/null-byte/oversize), pipeline, MCP tools, LLM.

Reranking is enabled by default; `RAG_RERANKER_TYPE` selects `keyword` or `cross_encoder`.
Pass `--no-rerank` to disable it for a search or retrieval evaluation.

## Evaluation limits

The repository ships evaluation tooling and a small public example, not a target-corpus result.
It does not include the documents users will query, their labeled queries and passage spans,
traces from an intended harness, or human-reviewed answer labels. Those inputs are required
before claiming quality on a real collection.

The keyword reranker remains the default. The CrossEncoder is available, but the default should
change only after held-out target-corpus results show an acceptable passage-quality, latency, and
memory tradeoff. The trace evaluator uses human labels; it is not an automatic hallucination
detector or model judge. Retrieval metrics are not answer-faithfulness metrics.

## Requirements

- Python 3.11+
- A GGUF embedding model **or** one of the API providers
- ~1GB disk for Qdrant data (grows with corpus)

## License

MIT — see [LICENSE](LICENSE).

## Contributors

- [@akshayvarala](https://github.com/akshayvarala) — owner
- [@manojkumar9121](https://github.com/manojkumar9121) — contributor
- [@bspk01](https://github.com/bspk01) — contributor
