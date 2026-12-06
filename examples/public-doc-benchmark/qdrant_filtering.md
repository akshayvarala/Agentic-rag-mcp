# Qdrant payload filtering

Qdrant stores JSON payload fields alongside vectors. A vector query can include payload conditions so results must meet metadata constraints as well as similarity. A `must` clause combines conditions with AND semantics; `should` expresses alternatives and `must_not` excludes matching points. Exact string matches are appropriate for keyword fields, while numeric constraints use range conditions.

Payload indexes speed filtering and help Qdrant's query planner choose a search strategy. Qdrant recommends creating indexes for fields used in dense-vector filters, preferably before ingesting the points so the HNSW graph can include filterable edges. Filtering during the search avoids the result loss that can happen when an unfiltered top-k list is filtered afterward.

Source: https://qdrant.tech/documentation/search-design/vector-search-filtering/
