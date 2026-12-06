# Agentic-RAG-MCP

Local-first RAG **retrieval engine** built as a plugin for agentic environments via the [Model Context Protocol (MCP)](https://modelcontextprotocol.io).

> **The agent's own model handles generation.** This server retrieves relevant context — the agent reasons and answers. No redundant LLM loaded by the plugin.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-2.x-green.svg)](https://modelcontextprotocol.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-59%20passing-brightgreen.svg)](#testing)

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
| **Accuracy evaluation** | Retrieval ranking metrics plus an annotated harness-trace evaluator for tool choice and answer grounding |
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
| `rag.search(query, top_k, document_id?, file_type?, source?)` | **Primary tool.** Ranked chunks with scores + metadata |
| `rag.evaluate(fixture_path, top_k?)` | Retrieval accuracy against a JSON query fixture (precision@k, recall@k, MRR) |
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

Retrieval quality can be measured against a JSON fixture of queries and their relevant
documents. The fixture lives inside the allowed input directory (MCP) or anywhere the CLI
can read it (CLI):

```json
{
  "queries": [
    {"query": "What is retrieval augmented generation?", "relevant_documents": ["notes.txt"]}
  ]
}
```

Run from the CLI:

```bash
python -m rag.cli evaluate fixture.json --top-k 5
```

or via the MCP tool `rag.evaluate(fixture_path, top_k?)`.
Metrics reported per query and in aggregate: document-level **precision@k** (relevant distinct
documents divided by distinct documents returned in the top-k chunks), **recall@k** (distinct
relevant documents retrieved divided by total distinct relevant expected), **mean reciprocal
rank (MRR)** of the first relevant distinct document, and **nDCG@k** for document ordering.
Relevance is matched by the
`source_document` metadata on each returned chunk (case-insensitive); a document's rank is its
first position among the distinct returned documents.

Compare the dense-retrieval baseline, the keyword heuristic, and the CrossEncoder on the same
fixture and indexed collection. The configured keyword heuristic is the default; set
`RAG_RERANKER_TYPE=cross_encoder` in `.env` for the model run.

```bash
python -m rag.cli evaluate fixture.json --top-k 5 --no-rerank
python -m rag.cli evaluate fixture.json --top-k 5
```

The second command uses the configured reranker. Set `RAG_RERANKER_TYPE=cross_encoder` and
`RAG_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2` in `.env`, then run it again to
measure the learned reranker. The first use downloads the model if it is not cached; subsequent
inference is local. CrossEncoder scores are ranking signals, not calibrated confidence values.

The repository includes a small source-linked [public document benchmark](examples/public-doc-benchmark/)
with 16 labeled retrieval queries. Its [recorded results](examples/public-doc-benchmark/RESULTS.md)
show a sample comparison only; they do not predict performance on another document collection.

## Harness and answer evaluation

The MCP server deliberately does not generate answers or decide whether to call itself. To
measure optional tool use and answer grounding, export representative harness runs to JSON and
manually label whether each request needs indexed documents, whether the harness called MCP,
whether each answer claim is supported by the returned context, and whether the answer is
correct against a trusted reference. Then run:

```bash
python -m rag.cli evaluate-agent agent-trace.json
```

Trace format:

```json
{
  "cases": [
    {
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

The report includes tool-use precision/recall/F1, annotated claim faithfulness and unsupported
claim rate for calls that used MCP, and correctness accuracy where labeled. These answer metrics
depend on the quality of human labels; they are not an automatic model-judge score. Keep the
trace set fixed and report its size with any results.

## Architecture

```
src/rag/
├── config.py          # Pydantic BaseSettings from .env
├── logging.py         # Structured logging (stderr-safe for MCP stdio)
├── errors.py          # RAGError + Conversion/Embedding/VectorStore/Security/Config/LLM/...
├── metadata.py        # Index metadata tracking
├── pipeline.py        # convert → chunk → embed → store → search
├── cli.py             # ingest / search / get-chunk / status / models / evaluate / serve
├── converters/        # DocumentConverter ABC + MarkItDown
├── chunking/          # Overlapping text chunker with positions
├── embeddings/        # base + qwen_local + st_local + openai + cohere + registry
├── llm/               # Optional standalone LLM (llama-cpp) — NOT used by agent
├── vectorstore/       # VectorStore ABC + Qdrant local
├── retrieval/         # Retriever + keyword and CrossEncoder rerankers
├── evaluation.py      # Retrieval fixture metrics: precision/recall/MRR/nDCG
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
# 59 passed
```

Covers: chunking, converters, embeddings, vector store, retrieval,
reranking (wiring + overlap score), accuracy evaluation, security
(traversal/absolute-path/null-byte/oversize), pipeline, CLI, MCP tools, LLM.

Reranking is enabled by default; `RAG_RERANKER_TYPE` selects `keyword` or `cross_encoder`.
Pass `--no-rerank` to disable it for a search or retrieval evaluation.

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
