# Local retrieval

`ml.retrieval.LocalDocumentIndex` provides a local SQLite FTS5 keyword index.
It stores source identifiers, titles, URIs, license and version metadata,
categories, content hashes, review states, and overlapping text chunks.
Search results carry this metadata so callers can display source attributions.

Documents must be added explicitly with non-empty provenance metadata and a
review status. Search excludes pending and rejected documents by default.
Reusing a source ID with different content is rejected; delete it before
re-indexing. The index does not fetch URLs or read files on its own.

This implementation is lexical retrieval only. It does not provide embeddings,
vector search, hybrid ranking, or reranking. It is available through authenticated
local API endpoints:

- `POST /api/knowledge/documents` adds a document and provenance metadata.
- `GET /api/knowledge/documents` lists indexed source metadata.
- `POST /api/knowledge/documents/{source_id}/review` records a human review
  status (`approved` or `rejected`).
- `GET /api/knowledge/search?q=...&limit=5` searches approved sources only and
  returns matching text with its attribution.
- `DELETE /api/knowledge/documents/{source_id}` removes a source and its chunks.

The review status is an operator-entered declaration, not independent legal
verification. Retrieved text is marked `retrieved_unverified`. The local
`POST /api/generate` request can opt in with `use_retrieval: true`; only
approved chunks are considered, the API attempts to fit excerpts into the
model's configured context, and returned metadata includes source IDs and
hashes. If the context cannot fit the retrieval instruction budget, the request
fails with HTTP 422 rather than silently dropping the sources. The v1 streaming
endpoints and optional external backends do not use retrieval.

The SQLite database is local workspace data and is not tenant-isolated; do not
expose a shared index to multiple users or remote clients.
