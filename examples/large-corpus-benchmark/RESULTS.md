# Larger-corpus retrieval k sweep

Run date: 2026-12-06. This exploratory run tests retrieval precision/recall at several output
sizes; it is not a production or held-out result.

## Corpus and method

- 14 documents: the two locally supplied course PDFs plus 12 Project Gutenberg eBooks listed in
  [`corpus_manifest.json`](corpus_manifest.json).
- The PDFs were extracted to UTF-8 text with `pdftotext -enc UTF-8 -layout -nopgbrk`; they are not
  redistributed here. The extractor emitted three compressed-stream warnings, so inspect the
  extracted text before relying on these PDF results.
- 9,000 indexed chunks; chunk size 1,200 characters, overlap 200.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`; local Qdrant, cosine similarity.
- 47 answerable queries: 27 fact lookups and 20 paraphrases, each with one exact passage label.
  The query set was authored for this run and validated against the normalized local corpus; it
  is not an independent human-reviewed benchmark. The fixture is not committed because its PDF
  evidence quotes derive from locally supplied course material.
- Candidate multiplier: 3 for the keyword reranker. The dense baseline retrieves `k` candidates;
  keyword reranking fetches up to `3k` before returning `k`.

## Results

Precision and recall are averages over the 47 queries. Document metrics rank distinct source
files; passage metrics use the labeled spans and a 0.5 minimum overlap. Values below are shown as
percentages. Warm p95 is query latency, including embedding and retrieval, measured in this run.

| k | Dense doc P/R | Dense passage P/R | Keyword doc P/R | Keyword passage P/R | Keyword warm p95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 78.7 / 78.7 | 17.0 / 17.0 | 76.6 / 76.6 | 19.2 / 19.2 | 34.7 ms |
| 3 | 72.0 / 85.1 | 10.6 / 31.9 | 73.1 / 89.4 | 14.2 / 36.2 | 32.8 ms |
| 5 | 69.8 / 93.6 | 9.4 / 40.4 | 70.9 / 91.5 | 11.1 / 48.9 | 35.2 ms |
| 10 | 64.8 / 95.7 | 6.8 / 55.3 | 68.3 / 95.7 | 7.7 / 61.7 | 37.2 ms |
| 20 | 53.8 / 97.9 | 4.2 / 63.8 | 52.6 / 97.9 | 4.4 / 70.2 | 39.1 ms |
| 30 | 48.5 / 100.0 | 3.1 / 74.5 | 42.8 / 97.9 | 3.1 / 72.3 | 47.1 ms |
| 50 | 31.4 / 100.0 | 2.0 / 76.6 | 32.7 / 100.0 | 2.0 / 78.7 | 55.1 ms |
| 100 | 23.0 / 100.0 | 1.0 / 78.7 | 20.9 / 100.0 | 1.1 / 85.1 | 81.3 ms |

## Selected default: k=5

Use **k=5** as the default output size. With the keyword reranker it provides 91.5% document
recall and 48.9% passage recall while retaining 70.9% document precision. Its document-level
precision/recall F1 is 0.799, close to the sweep maximum of 0.804 at k=3. Moving from k=3 to k=5
adds 2.1 percentage points of document recall and 12.8 points of passage recall for a 0.5-point
drop in document F1.

Use k=10 explicitly when document recall is the priority: document recall rises to 95.7% and
passage recall to 61.7%, while passage precision falls to 7.7%. At k=100, keyword passage recall
reaches 85.1%, but passage precision is only 1.1% and warm p95 is 81.3 ms. Returning that many
chunks is not a useful general default. Increasing k improves recall, but it does not repair poor
ranking for evidence that remains far down the result list.

These metrics are retrieval-only. No answer generator, harness trace, or answer-quality evaluation
was run. The two local PDFs and their evidence text are not included in this repository. For the
aggregate measurements without query-level excerpts, see [`k_sweep.json`](k_sweep.json).
