# Qdrant search scores and thresholds

Qdrant vector search returns points ranked by similarity. A score threshold can remove results that are too weak for a configured model and use case. The threshold is model and metric dependent: for cosine similarity, higher scores are closer; for Euclidean distance, smaller distances are closer. A threshold should be selected by evaluating representative queries, not guessed from a score alone. Filtering can also use payload constraints and return stored payload fields with matching points.

The returned score describes vector similarity, not whether an answer is factually supported. An application should inspect the text and metadata of the retrieved passages and avoid treating a low or uncalibrated score as confidence in a generated answer.

Source: https://qdrant.tech/documentation/search/search/
