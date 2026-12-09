"""Hybrid retrieval: BM25 + TF-IDF, reranking, source attribution."""
from ml.retrieval.engine import RetrievalEngine, Document, chunk_text, detect_contradictions

__all__ = ["RetrievalEngine", "Document", "chunk_text", "detect_contradictions"]
