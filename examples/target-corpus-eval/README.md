# Target-corpus evaluation protocol

This directory contains templates for evaluating the retrieval server on the documents users
will actually query. The repository's public-document benchmark is a smoke-sized example; it is
not a substitute for this protocol.

The server is retrieval-only. Retrieval, tool-use, and answer-quality results are separate
measurements. Do not report retrieval metrics as hallucination or generation results.

## 1. Freeze the collection

Record and keep fixed:

- the indexed document subset (paths, hashes, or a corpus snapshot ID)
- embedding provider and model
- Qdrant collection name and path
- chunk size and overlap
- candidate multiplier and top-k
- reranker configuration, including model revision if available

Create a dedicated collection for the benchmark. Re-ingestion now replaces a document's prior
chunks, but use a fresh collection when comparing index configurations.

## 2. Write queries and labels

Build the query set before tuning. Keep a development split and a held-out split in separate
fixture files. Cover:

- direct fact lookup
- paraphrases that do not reuse source wording
- exact identifiers, error strings, or code symbols
- questions that need more than one passage or document
- unanswerable questions whose evidence is absent from the index

For every answerable query, label:

- `relevant_documents`: values that match the `source_document` metadata exactly
- `relevant_passages`: one or more spans in the normalized Markdown that ingestion chunks
- `quote`: the supporting text
- `why`: a sentence explaining why that evidence answers the query

Spans refer to the **normalized Markdown**, not the original PDF/DOCX byte stream. The
`document` field is used for retrieval matching and should match `source_document` metadata. If
the normalized file has a different path, add `normalized_document` for validation:

```json
{
  "document": "policy.pdf",
  "normalized_document": "normalized/policy/policy.md",
  "start_char": 1840,
  "end_char": 1996,
  "quote": "Returns are accepted within 30 days of delivery.",
  "why": "This sentence states the return window asked for by the query."
}
```

For every unanswerable query, explain why the evidence is absent. Do not give an unanswerable
query relevant documents or passages; the loader rejects that contradiction.

Character offsets are sensitive to line endings. Generate spans from the exact normalized file
that will be ingested, and pin line endings (for example with `.gitattributes`) when the corpus
is versioned.

A passage may use `chunk_id` instead of a span. Chunk IDs depend on the chunking configuration
and the stable-ID scheme, so they are only portable for a frozen index. Prefer character spans
for labels that should survive re-chunking.

## 3. Validate the fixture

```bash
rag validate-fixture target-eval/dev.json \
  --documents-dir /path/to/normalized-markdown
```

The validator checks schema, duplicate IDs, span bounds, quote containment, and the presence of
`why`, and warns when an unanswerable query lacks a `why_unanswerable` note. It exits non-zero
when the fixture is invalid.

## 4. Calibrate an abstention threshold

```bash
rag calibrate-threshold target-eval/dev.json --top-k 5 --output target-eval/calibration.json
```

This measures the best dense cosine similarity for each query and sweeps thresholds. It reports
ROC AUC, the recommended floor, and the answerable-retrieval / unanswerable-abstention tradeoff.
The gate is applied before reranking. Reranker scores are not calibrated probabilities and must
not be used as the acceptance threshold.

If ROC AUC is close to 0.5, the score does not separate answerable from unanswerable queries;
do not force a threshold. Revisit embeddings, chunking, filters, or the query set instead.

Set the chosen floor only after measuring it:

```env
RAG_RETRIEVAL_MIN_SCORE=0.47
```

Calibrate on the development split and verify on the held-out split. A threshold selected on
all queries is a tuning result, not a held-out result.

## 5. Compare rerankers on the same index

```bash
rag compare target-eval/dev.json \
  --top-k 5 \
  --candidates 3 \
  --min-score 0.47 \
  --output target-eval/comparison.json \
  --report target-eval/RESULTS.md
```

The comparison runs dense retrieval, keyword reranking, and the local CrossEncoder against the
same fixture and collection. Review:

- document and passage precision, recall, MRR, and nDCG
- per-query failures, especially missed supporting passages
- false-positive queries accepted above the threshold
- latency mean, p50, p95, and cold-start time
- approximate process memory delta
- first-run model download and model load cost

Choose the default from the held-out result and the operating tradeoff. A reranker that improves
aggregate MRR but adds hundreds of milliseconds or changes passage coverage may or may not be
appropriate for the harness.

## 6. Capture harness traces

Use the intended harness, not a synthetic mock. For each request, retain:

- user query
- whether the harness called `rag.search`
- whether the query genuinely needed indexed evidence
- retrieved chunk IDs and text
- generated answer and trusted reference answer
- human-reviewed claim-support labels
- human-reviewed overall correctness

Use `agent_trace.template.json` as the trace shape. Include requests that should be answered
directly so tool-use precision is meaningful.

```bash
rag evaluate-agent target-eval/agent-trace.json \
  --output target-eval/agent-results.json \
  --gate tool_use.f1>=0.90 \
  --gate answer_grounding.faithfulness>=0.90 \
  --gate answer_correctness.accuracy>=0.80
```

Inspect `tool_use.false_positive_cases` and `tool_use.false_negative_cases` separately.
Faithfulness only covers annotated claims from cases that called MCP; it is not an automatic
hallucination detector.

## 7. Turn the baseline into regression gates

After recording a stable held-out baseline, add gates to CI or release checks:

```bash
rag evaluate target-eval/held-out.json \
  --top-k 5 --min-score 0.47 \
  --gate passage_metrics.recall_at_k>=0.85 \
  --gate passage_metrics.ndcg_at_k>=0.75 \
  --gate latency_ms.p95_ms<=500

rag evaluate-agent target-eval/agent-trace.json \
  --gate tool_use.f1>=0.90 \
  --gate answer_grounding.unsupported_claim_rate<=0.10
```

Set limits from measured baseline performance, not arbitrary round numbers. Gate failures exit
with code 2. Missing or renamed metrics fail closed.

## Definition of done

- Another person can validate every labeled span and understand why it supports its query.
- The held-out fixture and index configuration are reproducible.
- The reranker default is supported by target-corpus passage metrics, latency, and memory.
- A threshold is calibrated and verified, or the report states that no stable threshold exists.
- Harness traces show when retrieval was needed and when it was correctly skipped.
- Answer faithfulness and correctness come from harness outputs with human-reviewed labels.
- Retrieval-only metrics are never described as answer or hallucination metrics.
