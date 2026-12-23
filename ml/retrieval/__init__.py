"""Local retrieval utilities for Veyra advanced chat."""

from ml.retrieval.index import LocalDocumentIndex, RetrievedChunk
from ml.retrieval.rag import LocalTextIndex, RetrievedChunk as RagChunk, build_rag_prompt

# Backwards-compatible aliases: the document index chunk is the historical
# ``RetrievedChunk``; the newer RAG chunk stays available as ``RagChunk``.
IndexedChunk = RetrievedChunk

__all__ = [
    "LocalTextIndex",
    "RetrievedChunk",
    "RagChunk",
    "build_rag_prompt",
    "LocalDocumentIndex",
    "IndexedChunk",
]
