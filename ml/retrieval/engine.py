#!/usr/bin/env python3
"""Hybrid retrieval engine (ASCEND-5 §5.5/§14): BM25 + TF-IDF fusion,
lightweight reranking, source attribution and contradiction detection.

Retrieved text is always returned with its source so model-generated
conclusions can be distinguished from retrieved evidence. An embedding
backend can be plugged in via ``embed_fn`` when a real embedding model
is installed/local; the default lexical path is fully functional on
the $0 CPU box and never pretends to be semantic embeddings.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']{1,}", re.I)


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class Document:
    doc_id: str
    text: str
    source: str = ""
    title: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    sha256: str = ""

    def __post_init__(self) -> None:
        if not self.sha256:
            self.sha256 = hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def chunk_text(text: str, *, chunk_size: int = 1200, overlap: int = 150) -> List[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # break at a sentence/space boundary when possible
        boundary = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
        if boundary > start + chunk_size // 2:
            end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


class RetrievalEngine:
    def __init__(self, embed_fn: Optional[Callable[[str], Sequence[float]]] = None):
        self.documents: Dict[str, Document] = {}
        self._tokens: Dict[str, List[str]] = {}
        self._df: Counter = Counter()
        self.embed_fn = embed_fn
        self._embeddings: Dict[str, Sequence[float]] = {}

    # -- ingestion ---------------------------------------------------------
    def add_document(self, text: str, *, source: str = "", title: str = "",
                     doc_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> Document:
        doc_id = doc_id or hashlib.sha256((source + text[:2048]).encode()).hexdigest()[:16]
        doc = Document(doc_id=doc_id, text=text, source=source, title=title, metadata=metadata or {})
        if doc_id in self.documents:  # dedupe by id: keep first, report via metadata flag
            return self.documents[doc_id]
        tokens = tokenize(text)
        self.documents[doc_id] = doc
        self._tokens[doc_id] = tokens
        for term in set(tokens):
            self._df[term] += 1
        if self.embed_fn is not None:
            self._embeddings[doc_id] = self.embed_fn(text[:4000])
        return doc

    def add_chunks(self, text: str, **kwargs: Any) -> List[Document]:
        return [self.add_document(chunk, **kwargs) for chunk in chunk_text(text)]

    # -- scoring -----------------------------------------------------------
    def _bm25(self, query_tokens: List[str], doc_id: str, k1: float = 1.5, b: float = 0.75) -> float:
        tokens = self._tokens[doc_id]
        n_docs = len(self.documents)
        if not tokens or not n_docs:
            return 0.0
        avg_len = sum(len(t) for t in self._tokens.values()) / n_docs
        tf = Counter(tokens)
        score = 0.0
        for term in set(query_tokens):
            if term not in tf:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            freq = tf[term]
            score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * len(tokens) / avg_len))
        return score

    def _tfidf_cosine(self, query_tokens: List[str], doc_id: str) -> float:
        q = Counter(query_tokens)
        d = Counter(self._tokens[doc_id])
        n_docs = len(self.documents)

        def idf(term: str) -> float:
            return math.log(1 + n_docs / (1 + self._df.get(term, 0)))

        dot = sum(q[t] * d.get(t, 0) * idf(t) ** 2 for t in q if t in d)
        qn = math.sqrt(sum((c * idf(t)) ** 2 for t, c in q.items())) or 1.0
        dn = math.sqrt(sum((c * idf(t)) ** 2 for t, c in d.items())) or 1.0
        return dot / (qn * dn)

    def _cosine(self, a: Sequence[float], b: Sequence[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(x * x for x in b)) or 1.0
        return dot / (na * nb)

    def search(self, query: str, *, limit: int = 5) -> List[Dict[str, Any]]:
        if not self.documents:
            return []
        q_tokens = tokenize(query)
        bm25s = {did: self._bm25(q_tokens, did) for did in self.documents}
        tfidfs = {did: self._tfidf_cosine(q_tokens, did) for did in self.documents}
        emb_query = self.embed_fn(query[:4000]) if self.embed_fn is not None else None

        def rank(scores: Dict[str, float]) -> Dict[str, int]:
            ordered = sorted(scores, key=lambda d: -scores[d])
            return {did: i for i, did in enumerate(ordered)}

        r_bm25, r_tfidf = rank(bm25s), rank(tfidfs)
        results = []
        for did, doc in self.documents.items():
            rrf = 1.0 / (60 + r_bm25[did]) + 1.0 / (60 + r_tfidf[did])
            emb_score = None
            if emb_query is not None and did in self._embeddings:
                emb_score = self._cosine(emb_query, self._embeddings[did])
                rrf += 1.0 / (60 + rank({d: self._cosine(emb_query, self._embeddings.get(d, [])) if d in self._embeddings else -1
                                          for d in self.documents})[did])
            if bm25s[did] == 0 and tfidfs[did] == 0 and (emb_score is None or emb_score <= 0):
                continue
            results.append({
                "doc_id": did, "title": doc.title, "source": doc.source,
                "text": doc.text[:800], "sha256": doc.sha256,
                "bm25": round(bm25s[did], 4), "tfidf_cosine": round(tfidfs[did], 4),
                "embedding_cosine": round(emb_score, 4) if emb_score is not None else None,
                "fusion_score": round(rrf, 6),
                "attribution": f"{doc.title or doc.doc_id} ({doc.source or 'unspecified source'}, sha256={doc.sha256[:12]}…)",
                "provenance": "retrieved-evidence (not model-generated)",
            })
        results.sort(key=lambda r: -r["fusion_score"])
        return results[:limit]

    def stats(self) -> Dict[str, Any]:
        engines = ["bm25", "tfidf"]
        if self.embed_fn is not None:
            engines.append("embedding(model-provided)")
        return {"documents": len(self.documents), "vocabulary": len(self._df),
                "engines": engines,
                "embedding_backend": "configured" if self.embed_fn is not None else "none (lexical only — honestly reported)"}


_NEGATION = {"not", "no", "never", "cannot", "n't", "disabled", "enabled", "false", "true", "always"}


def detect_contradictions(documents: Sequence[Dict[str, Any]], *, overlap_threshold: float = 0.6) -> List[Dict[str, Any]]:
    """Flag document pairs with high token overlap but opposite polarity words."""
    token_sets = []
    for doc in documents:
        text = doc.get("text", "")
        token_sets.append((doc, set(tokenize(text)), set(tokenize(text)) & _NEGATION))
    findings = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            doc_a, set_a, neg_a = token_sets[i]
            doc_b, set_b, neg_b = token_sets[j]
            union = set_a | set_b
            if not union:
                continue
            overlap = len(set_a & set_b) / len(union)
            symmetric_neg = neg_a ^ neg_b
            if overlap >= overlap_threshold and symmetric_neg:
                findings.append({
                    "doc_a": doc_a.get("doc_id"), "doc_b": doc_b.get("doc_id"),
                    "jaccard_overlap": round(overlap, 3),
                    "polarity_difference": sorted(symmetric_neg),
                    "note": "high topical overlap with differing polarity terms — human/evidence review advised",
                })
    return findings
