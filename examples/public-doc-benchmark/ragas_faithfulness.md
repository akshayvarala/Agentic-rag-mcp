# Faithfulness in retrieval-augmented generation

RAG answer evaluation separates retrieval quality from answer quality. Faithfulness asks whether the generated response is factually consistent with the retrieved context. It is distinct from answer correctness against an external reference: an answer can follow its context yet still be wrong if the source is incomplete or outdated. Context precision and context recall assess whether relevant information was retrieved, while answer relevance asks whether the response addresses the question.

Faithfulness is measured on a question, retrieved context, and generated response. A retrieval-only service that does not generate responses cannot calculate this metric by itself; evaluation must include the output from the client harness or an explicitly chosen generator. Automated judge metrics are estimates and should be checked against human-reviewed examples.

Source: https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/
