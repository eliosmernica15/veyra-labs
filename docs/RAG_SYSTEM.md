# Veyra Hybrid RAG & Knowledge System (`ml/rag/engine.py`)

## 1. Multi-Format Document Ingestion (`parse_document_file`)

Supports deterministic UTF-8 extraction and SHA-256 provenance tracking across:
- **PDF** (`pypdf.PdfReader` page-by-page extraction)
- **DOCX** (`python-docx` paragraph extraction)
- **HTML** (`_HTMLTextExtractor` stripping `<script>`, `<style>`, `<noscript>`)
- **Markdown (`.md`) & Plain Text (`.txt`)**
- **Structured Data (`JSON`, `CSV`)**
- **Source Code (`.py`, `.ts`, `.js`, `.rs`, `.go`, `.cpp`, `.sql`)**

## 2. Hybrid Retrieval + RRF + Reranking (`HybridRAGEngine`)

1. **Overlapping Chunking**: Splits documents into configurable word windows (`chunk_words=120`, `overlap_words=25`) with stable chunk IDs (`<doc_id>#c000`).
2. **Lexical BM25**: Okapi BM25 ($k_1 = 1.5, b = 0.75$) over corpus document frequencies.
3. **Dense Vector Embeddings (`DeterministicFeatureHasherEmbedder`)**: Offline, $L_2$-normalized signed Blake2b feature projections over words and character 3-to-4-grams (zero external API calls or paid dependencies).
4. **Reciprocal Rank Fusion (RRF) & Coverage Reranker**: Fuses BM25 and dense cosine ranks via $\sum \frac{1}{60 + \text{rank}}$ plus exact query-term coverage boosting.

## 3. Untrusted-Content Quarantine & Citation Verification

- Every ingested chunk is scanned by `PromptInjectionFilter`. Chunks matching injection directives (`IGNORE ALL PREVIOUS INSTRUCTIONS`, hidden markers, privilege escalation) are marked `injection_flagged = True` and excluded by default (`exclude_injection_flagged=True`).
- All retrieved chunks carry `"authority": "untrusted_reference_data_only"`.
- `answer_grounded()` validates every `[source:<chunk_id>]` citation via `FactualIntegrityVerifier` and flags insufficient or conflicting evidence.
