# Public document retrieval benchmark

Run date: 2026-12-06. This is a small reproducibility check using the five paraphrased,
source-linked documents in this directory and the 16 document-level relevance labels in
`retrieval_fixture.json`. It is not a result for a user's private corpus.

## Setup

- Documents: 5
- Queries: 16
- Chunking: 700 characters with 100-character overlap
- Chunks indexed: 15
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector store: local Qdrant, cosine similarity
- Rerank candidate multiplier: 3; output top-k: 3
- CrossEncoder: `cross-encoder/ms-marco-MiniLM-L6-v2`
- Relevance unit: distinct source documents; one expected relevant document per query

## Results

| Configuration | Precision@3 | Recall@3 | MRR | nDCG@3 |
|---|---:|---:|---:|---:|
| Dense retrieval only | 0.6250 | 1.0000 | 0.9062 | 0.9308 |
| Keyword overlap reranker | 0.5312 | 1.0000 | 1.0000 | 1.0000 |
| CrossEncoder reranker | 0.5625 | 1.0000 | 1.0000 | 1.0000 |

Both rerankers moved the labeled relevant document into first place on all 16 queries, while
dense retrieval ranked it below first on 3 queries. Precision@3 fell with reranking because
the top three chunks covered more distinct non-relevant documents on this fixture. The
CrossEncoder was slightly higher than keyword overlap on precision@3, but both had the same
MRR and nDCG here. This small, hand-authored corpus is too limited to establish a general
reranker advantage; test on the target collection before choosing a default.

No answer generator or target harness was run, so these are retrieval metrics only. Answer
faithfulness, correctness, and optional MCP tool-use metrics require traces from the harness
that will use this server.

## Reproduce

From the repository root, ingest each Markdown file once, then run the retrieval fixture:

```powershell
Get-ChildItem examples/public-doc-benchmark/*.md | ForEach-Object { python -m rag.cli ingest $_.FullName }
python -m rag.cli evaluate examples/public-doc-benchmark/retrieval_fixture.json --top-k 3 --no-rerank
python -m rag.cli evaluate examples/public-doc-benchmark/retrieval_fixture.json --top-k 3
$env:RAG_RERANKER_TYPE = "cross_encoder"
python -m rag.cli evaluate examples/public-doc-benchmark/retrieval_fixture.json --top-k 3
Remove-Item Env:RAG_RERANKER_TYPE
```

The configured keyword reranker is used for the second command. The CrossEncoder's first use
downloads the model if it is not cached locally.
