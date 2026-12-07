# GENESIS-11: 6-Layer Memory, Token-Aware Compression & Research Hybrid RAG

## 1. Hybrid Reciprocal Rank Fusion + Authority/Freshness Reranking (`ml/rag/research_engine.py`)
`HybridEvidenceRetriever` combines:
- **Sparse Lexical BM25** ($k_1 = 1.5, b = 0.75$) for exact identifier, API symbol, and numeric matching.
- **Dense Normalized Character-3gram Hashing Embeddings** (`EMBED_DIM = 128`) for morphological and paraphrase recall.
- **Reciprocal Rank Fusion (RRF)** weighted by source `authority_tier` $\in [0, 1]$ and `timestamp_epoch` temporal freshness, ensuring newer primary specifications outrank stale secondary notes.

## 2. Provenance & Contradiction Graph (`EvidenceGraphBuilder`)
Builds a NetworkX directed evidence graph (`evidence -> query` and `source_i <-> source_j` conflict edges) that automatically detects:
- **Numeric Disagreements** (e.g., `Spec v2: max_batch_limit is 64` vs `Old Note: max_batch_limit is 16`).
- **Polarity Contradictions** (affirmative vs negated claims on shared entity-predicate signatures).
Conflicting claims are explicitly surfaced in `contradictions` rather than silently averaged or hidden.

## 3. Token-Aware Context Compressor (`TokenAwareContextCompressor`)
Compresses long multi-turn working contexts under a hard `max_token_budget` while guaranteeing:
1. All `system` instructions and `pinned=True` evidence chunks are preserved verbatim.
2. Salient intermediate sentences containing citations (`[source:...]`), inline code, numbers, or safety constraints are distilled into a structured summary block.
3. The most recent `keep_recent_turns` dialogue turns remain intact.
