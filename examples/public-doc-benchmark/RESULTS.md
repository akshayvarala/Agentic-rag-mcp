# Public document retrieval benchmark

Run date: 2026-12-06. This is a small reproducibility check using the five paraphrased,
source-linked documents in this directory and the 22 labeled queries in `retrieval_fixture.json`
(18 answerable with 20 passage labels, plus 4 unanswerable queries). It is not a
result for a user's private corpus.

## Setup

- Documents: 5
- Queries: 18 answerable, 4 unanswerable
- Passage labels: 20; overlap threshold 0.5
- Chunking: 700 characters with 100-character overlap
- Chunks indexed: 15
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector store: local Qdrant, cosine similarity
- Rerank candidate multiplier: 3; output top-k: 3
- CrossEncoder: `cross-encoder/ms-marco-MiniLM-L6-v2`
- Relevance units: distinct source documents and labeled character spans

## Results without an abstention threshold

| Configuration | Doc P@3 | Doc R@3 | Doc MRR | Doc nDCG@3 | Passage P@3 | Passage R@3 | Passage MRR | Passage nDCG@3 | Warm p95 | RSS delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense retrieval only | 0.6667 | 1.0000 | 0.9167 | 0.9385 | 0.3704 | 1.0000 | 0.8426 | 0.8829 | 30.3 ms | 491.4 MB |
| Keyword overlap reranker | 0.5833 | 1.0000 | 1.0000 | 1.0000 | 0.3704 | 1.0000 | 0.9444 | 0.9590 | 33.0 ms | 0.9 MB |
| CrossEncoder reranker | 0.6111 | 1.0000 | 1.0000 | 1.0000 | 0.3704 | 1.0000 | 1.0000 | 1.0000 | 390.2 ms | 133.1 MB |

The CrossEncoder moved the labeled supporting chunk to first place on every answerable query.
Keyword overlap did so on 16 of 18, and dense retrieval on 13 of 18. Document precision@3 fell
from 0.6667 with dense retrieval to 0.5833 with keyword overlap and 0.6111 with the
CrossEncoder, because their top three chunks covered more distinct non-relevant documents on
this fixture. The CrossEncoder matched perfect passage MRR and nDCG, but its warm p95 was about
360 ms higher than dense retrieval and it added about 133 MB after the embedding model was
loaded. Keyword overlap stayed within a few milliseconds of dense retrieval and added about 1 MB.

The dense row's RSS delta includes loading the embedding model (about 491 MB). The keyword and
CrossEncoder deltas are incremental after that model was loaded. The CrossEncoder's first query
took about 3.8 s to load the cached model; a first run that downloads the model will take longer.
These are approximate process working-set measurements, not isolated model memory.

## Threshold calibration

The four unanswerable queries had dense top scores of 0.235, 0.264, 0.282, and 0.454. The 18
answerable queries scored from 0.381 to 0.813. A sweep found a recommended dense cosine floor of
**0.479435**:

- ROC AUC: 0.9861
- Answerable queries retrieved above the floor: 17 / 18 (0.9444)
- Unanswerable queries abstained: 4 / 4 (1.0000)
- Balanced accuracy: 0.9722; accuracy: 0.9545

The single miss is `q03` ("What should a RAG harness do when retrieved passages do not support
its answer?"), which scored 0.381. This is exactly the tradeoff the threshold makes: all four
unanswerable questions abstain, one answerable question now returns no evidence. On so few
queries, the threshold should be treated as a worked example, not a calibrated production value.

With `--min-score 0.479435`:

| Configuration | Doc R@3 | Passage R@3 | Passage MRR | Passage nDCG@3 | Abstention accuracy | Warm p95 |
|---|---:|---:|---:|---:|---:|---:|
| Dense retrieval only | 0.9444 | 0.9444 | 0.8148 | 0.8479 | 0.9545 | 29.0 ms |
| Keyword overlap reranker | 0.9444 | 0.9444 | 0.8889 | 0.9034 | 0.9545 | 29.2 ms |
| CrossEncoder reranker | 0.9444 | 0.9444 | 0.9444 | 0.9444 | 0.9545 | 390.3 ms |

## Interpretation

The small, hand-authored corpus is too limited to establish a general reranker advantage or a
production threshold. It does show that passage labels, unanswerable queries, latency, and memory
can be measured with the same index and fixture. Choose a default only after running the protocol
in `../target-corpus-eval/` against the actual target collection and a held-out query set.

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
  --top-k 3 --candidates 3 `
  --output comparison.json --report comparison.md

python -m rag.cli calibrate-threshold examples/public-doc-benchmark/retrieval_fixture.json `
  --top-k 3 --output calibration.json

python -m rag.cli compare examples/public-doc-benchmark/retrieval_fixture.json `
  --top-k 3 --candidates 3 --min-score 0.479435 `
  --output comparison-threshold.json --report comparison-threshold.md
```

Re-ingesting a document replaces its prior chunks, so the five-file loop does not duplicate
points. Use a fresh `RAG_QDRANT_PATH` when comparing a different chunking or embedding
configuration.
