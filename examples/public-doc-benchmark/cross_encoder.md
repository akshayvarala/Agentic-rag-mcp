# Cross-encoder reranking

A CrossEncoder receives a pair of texts together, typically a user query and a candidate passage, and emits a relevance score. Unlike a bi-encoder, it does not precompute a reusable vector for each passage. It is therefore more expensive to run over a whole corpus, but can provide better pairwise relevance judgments on a small candidate set.

A common retrieval pattern is to use fast vector search to retrieve candidate passages, then apply a CrossEncoder to reorder only those candidates. The `cross-encoder/ms-marco-MiniLM-L6-v2` model is trained for passage retrieval and is one documented option. Its score is useful for ordering; unless separately calibrated, it should not be interpreted as a probability that the answer is correct.

Source: https://www.sbert.net/docs/cross_encoder/pretrained_models.html
