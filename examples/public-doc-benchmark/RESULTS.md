# Public document retrieval benchmark

Run date: 2026-12-06. This is a small reproducibility check using the five paraphrased,
source-linked documents in this directory and the 22 labeled queries in `retrieval_fixture.json`
(18 answerable with 20 passage labels, plus 4 unanswerable queries). This run uses **top-k=10**.
It is not a result for a user's private corpus.

## Setup

- Documents: 5
- Queries: 18 answerable, 4 unanswerable
- Passage labels: 20; overlap threshold 0.5
- Chunking: 700 characters with 100-character overlap
- Chunks indexed: 15
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector store: local Qdrant, cosine similarity
- Rerank candidate multiplier: 3; output top-k: 10
- CrossEncoder: `cross-encoder/ms-marco-MiniLM-L6-v2`
- Relevance units: distinct source documents and labeled character spans

The index contains only 15 chunks, so the 30-candidate request (top-k × multiplier) is capped
by the collection size. Precision@10 is lower than precision@3 because it counts relevant
retrieved chunks over the larger returned set; recall and ordering metrics make the ranking
tradeoff clearer.

## Results without an abstention threshold

| Configuration | Doc P@10 | Doc R@10 | Doc MRR | Doc nDCG@10 | Passage P@10 | Passage R@10 | Passage MRR | Passage nDCG@10 | Warm p95 | RSS delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense retrieval only | 0.2361 | 1.0000 | 0.9167 | 0.9385 | 0.1111 | 1.0000 | 0.8426 | 0.8829 | 10.9 ms | 491.0 MB |
| Keyword overlap reranker | 0.2361 | 1.0000 | 1.0000 | 1.0000 | 0.1111 | 1.0000 | 0.9444 | 0.9590 | 11.8 ms | 0.9 MB |
| CrossEncoder reranker | 0.2306 | 1.0000 | 1.0000 | 1.0000 | 0.1111 | 1.0000 | 1.0000 | 1.0000 | 287.9 ms | 123.4 MB |

The CrossEncoder ranked a labeled supporting chunk first on all 18 answerable queries; keyword
overlap did so on 16 of 18, and dense retrieval on 13 of 18. The CrossEncoder's warm p95 was
about 277 ms higher than dense retrieval. Keyword overlap stayed within a few milliseconds of
dense retrieval. These are measurements from this run and machine, not universal latency claims.

The dense row's RSS delta includes loading the embedding model (about 491 MB). Keyword and
CrossEncoder deltas are incremental after that model was loaded. The CrossEncoder's first query
took about 4.8 s to load the cached model; the dense first query took about 14.5 s, including
pipeline/model initialization. A first run that downloads models will take longer. These are
approximate process working-set measurements, not isolated model memory.

## Threshold calibration

Calibration was also run at top-k=10. The four unanswerable queries had dense top scores of
0.235, 0.264, 0.282, and 0.454. The 18 answerable queries scored from 0.381 to 0.813. The sweep
recommended a dense cosine floor of **0.479435**:

- ROC AUC: 0.9861
- Answerable queries retrieved above the floor: 17 / 18 (0.9444)
- Unanswerable queries abstained: 4 / 4 (1.0000)
- Balanced accuracy: 0.9722; accuracy: 0.9545

The single miss is `q03` ("What should a RAG harness do when retrieved passages do not support
its answer?"), which scored 0.381. On so few queries, the threshold is a worked example, not a
calibrated production value.

## Results with the calibrated threshold

With `--min-score 0.479435` and top-k=10:

| Configuration | Doc P@10 | Doc R@10 | Doc MRR | Doc nDCG@10 | Passage P@10 | Passage R@10 | Passage MRR | Passage nDCG@10 | Abstention accuracy | Warm p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense retrieval only | 0.2250 | 0.9444 | 0.8889 | 0.9034 | 0.1056 | 0.9444 | 0.8148 | 0.8479 | 0.9545 | 13.0 ms |
| Keyword overlap reranker | 0.2250 | 0.9444 | 0.9444 | 0.9444 | 0.1056 | 0.9444 | 0.8889 | 0.9034 | 0.9545 | 14.2 ms |
| CrossEncoder reranker | 0.2194 | 0.9444 | 0.9444 | 0.9444 | 0.1056 | 0.9444 | 0.9444 | 0.9444 | 0.9545 | 317.7 ms |

## Interpretation

The small, hand-authored corpus is too limited to establish a general reranker advantage or a
production threshold. The top-k=10 run retains perfect document recall without a threshold, but
one answerable query is intentionally rejected at the example threshold. Choose a default only
after running the protocol in `../target-corpus-eval/` against the actual target collection and a
held-out query set.

No answer generator or target harness was run, so these are retrieval metrics only. Answer
faithfulness, correctness, and optional MCP tool-use metrics require traces from the harness that
will use this server.

## Reproduce

From the repository root, use a fresh collection, ingest the five source documents, validate the
fixture, then run the comparison and calibration:

```powershell
$env:PYTHONPATH = "src"
$env:RAG_EMBEDDING_PROVIDER = "st"
$env:RAG_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
$env:RAG_QDRANT_PATH = "$env:TEMP\rag-public-benchmark"
$env:RAG_QDRANT_COLLECTION = "public_benchmark"
$env:RAG_DATA_DIR = "$env:TEMP\rag-public-benchmark-data"
$env:RAG_CHUNK_SIZE = "700"
$env:RAG_CHUNK_OVERLAP = "100"
$env:RAG_ENABLE_RERANKING = "false"

python -m rag.cli validate-fixture examples/public-doc-benchmark/retrieval_fixture.json `
  --documents-dir examples/public-doc-benchmark

@(
  "mcp_tools.md",
  "qdrant_filtering.md",
  "qdrant_search.md",
  "cross_encoder.md",
  "ragas_faithfulness.md"
) | ForEach-Object { python -m rag.cli ingest ("examples/public-doc-benchmark/" + $_) }

python -m rag.cli compare examples/public-doc-benchmark/retrieval_fixture.json `
  --top-k 10 --candidates 3 `
  --output comparison-k10.json --report comparison-k10.md

python -m rag.cli calibrate-threshold examples/public-doc-benchmark/retrieval_fixture.json `
  --top-k 10 --output calibration-k10.json

python -m rag.cli compare examples/public-doc-benchmark/retrieval_fixture.json `
  --top-k 10 --candidates 3 --min-score 0.479435 `
  --output comparison-k10-threshold.json --report comparison-k10-threshold.md
```

Re-ingesting a document replaces its prior chunks, so the five-file loop does not duplicate
points. Use a fresh `RAG_QDRANT_PATH` when comparing a different chunking or embedding
configuration.
