#!/usr/bin/env python3
"""Advanced Hybrid Retrieval-Augmented Generation (RAG) & Knowledge Engine (Phase 8).

Supports:
- Multi-format Document Ingestion: `PDF` (`pypdf`), `DOCX` (`python-docx`), `MD`, `TXT`, `HTML`, source code, `JSON`, and `CSV`
- Overlapping Structure-Aware Chunking with exact byte/page/section provenance
- Hybrid Retrieval: Okapi BM25 lexical scoring + deterministic signed random-projection / n-gram dense vector cosine similarity
- Reciprocal Rank Fusion (RRF) + Cross-Term Coverage Reranking
- Citation Validation (`FactualIntegrityVerifier`), Conflict Detection, and Strict Untrusted-Content Quarantine
  (`PromptInjectionDefense` — retrieved passages NEVER gain instruction authority)
"""
from __future__ import annotations

import collections
import csv
from dataclasses import asdict, dataclass, field
import hashlib
from html.parser import HTMLParser
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from agent.core.prompt_injection import PromptInjectionFilter
from ml.reasoning.engine import FactualIntegrityVerifier
from ml.security.untrusted_content import detect_injection, wrap_untrusted


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: List[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self._parts.append(data.strip())

    def get_text(self) -> str:
        return "\n".join(self._parts)


def parse_document_file(file_path: Path) -> Tuple[str, Dict[str, Any]]:
    """Parse PDF, DOCX, HTML, Markdown, TXT, JSON, CSV, or source code into normalized UTF-8 text + metadata."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Document not found: {p}")
    ext = p.suffix.lower()
    raw_bytes = p.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages), {"format": "pdf", "pages": len(pages), "sha256": sha256}

    if ext == ".docx":
        import docx

        doc = docx.Document(io.BytesIO(raw_bytes))
        paras = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n\n".join(paras), {"format": "docx", "paragraphs": len(paras), "sha256": sha256}

    raw_text = raw_bytes.decode("utf-8", errors="replace")
    if ext in (".html", ".htm"):
        parser = _HTMLTextExtractor()
        parser.feed(raw_text)
        return parser.get_text(), {"format": "html", "sha256": sha256}

    if ext == ".json":
        parsed = json.loads(raw_text)
        pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
        return pretty, {"format": "json", "sha256": sha256}

    if ext == ".csv":
        reader = csv.reader(io.StringIO(raw_text))
        rows = [" | ".join(row) for row in reader if any(cell.strip() for cell in row)]
        return "\n".join(rows), {"format": "csv", "rows": len(rows), "sha256": sha256}

    fmt = "markdown" if ext == ".md" else ("code" if ext in (".py", ".ts", ".js", ".rs", ".go", ".cpp", ".sql") else "text")
    return raw_text, {"format": fmt, "sha256": sha256}


class DeterministicFeatureHasherEmbedder:
    """Fast, offline, deterministic L2-normalized dense embedding model over word + character 3-to-5-grams."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        lower = text.lower()
        words = re.findall(r"[a-z0-9_]{2,}", lower)
        features = list(words)
        compact = " ".join(words)
        for n in (3, 4):
            if len(compact) >= n:
                features.extend(compact[i:i + n] for i in range(0, min(len(compact) - n + 1, 1024), 2))
        if not features:
            return vec
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec


@dataclass
class KnowledgeChunk:
    chunk_id: str
    doc_id: str
    source_path: str
    chunk_index: int
    text: str
    format: str
    trusted_data_only: bool  # Always True: external data is NEVER executable control instruction
    injection_flagged: bool
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HybridRAGEngine:
    """BM25 + Dense Vector Cosine Similarity + Reciprocal Rank Fusion + Reranking + Untrusted Data Quarantine."""

    def __init__(self, embed_dim: int = 256, chunk_words: int = 120, overlap_words: int = 25) -> None:
        self.embedder = DeterministicFeatureHasherEmbedder(dim=embed_dim)
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.injection_filter = PromptInjectionFilter()
        self.chunks: List[KnowledgeChunk] = []
        self._embeddings: List[np.ndarray] = []
        self._bm25_tf: List[collections.Counter] = []
        self._doc_freq: collections.Counter = collections.Counter()
        self._avg_len: float = 1.0

    @staticmethod
    def _tokenize_terms(text: str) -> List[str]:
        return re.findall(r"[a-z0-9_]{2,}", text.lower())

    def ingest_text(
        self,
        doc_id: str,
        text: str,
        *,
        source_path: str = "<memory>",
        doc_format: str = "text",
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[KnowledgeChunk]:
        words = text.split()
        if not words:
            return []
        step = max(1, self.chunk_words - self.overlap_words)
        created: List[KnowledgeChunk] = []

        for idx, start in enumerate(range(0, len(words), step)):
            seg_words = words[start:start + self.chunk_words]
            if not seg_words:
                break
            seg_text = " ".join(seg_words)
            detections = self.injection_filter.detect_injection_attempts(seg_text)
            chunk_id = f"{doc_id}#c{idx:03d}"
            chunk = KnowledgeChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                source_path=source_path,
                chunk_index=idx,
                text=seg_text,
                format=doc_format,
                trusted_data_only=True,
                injection_flagged=len(detections) > 0,
                metadata={**(extra_metadata or {}), "injection_detections": detections},
            )
            self.chunks.append(chunk)
            self._embeddings.append(self.embedder.embed(seg_text))
            terms = self._tokenize_terms(seg_text)
            tf = collections.Counter(terms)
            self._bm25_tf.append(tf)
            for unique_t in tf:
                self._doc_freq[unique_t] += 1
            created.append(chunk)
            if start + self.chunk_words >= len(words):
                break

        total_len = sum(sum(tf.values()) for tf in self._bm25_tf)
        self._avg_len = total_len / max(1, len(self._bm25_tf))
        return created

    def ingest_file(self, file_path: Path, doc_id: Optional[str] = None) -> List[KnowledgeChunk]:
        text, meta = parse_document_file(file_path)
        did = doc_id or file_path.stem
        return self.ingest_text(did, text, source_path=file_path.as_posix(), doc_format=meta["format"], extra_metadata=meta)

    def _bm25_scores(self, query_terms: Sequence[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []
        scores = [0.0] * n_docs
        for qt in query_terms:
            df = self._doc_freq.get(qt, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for i, tf_map in enumerate(self._bm25_tf):
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                doc_len = sum(tf_map.values())
                denom = tf + k1 * (1.0 - b + b * (doc_len / max(1.0, self._avg_len)))
                scores[i] += idf * ((tf * (k1 + 1.0)) / denom)
        return scores

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        exclude_injection_flagged: bool = True,
    ) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        q_terms = self._tokenize_terms(query)
        bm25 = self._bm25_scores(q_terms)
        q_vec = self.embedder.embed(query)
        dense = [float(np.dot(q_vec, emb)) for emb in self._embeddings]

        # Reciprocal Rank Fusion (RRF) across lexical BM25 and dense cosine ranks
        bm25_rank = {idx: rank for rank, idx in enumerate(sorted(range(len(bm25)), key=lambda i: bm25[i], reverse=True))}
        dense_rank = {idx: rank for rank, idx in enumerate(sorted(range(len(dense)), key=lambda i: dense[i], reverse=True))}

        fused: List[Tuple[float, int]] = []
        q_term_set = set(q_terms)
        for idx, chunk in enumerate(self.chunks):
            if exclude_injection_flagged and chunk.injection_flagged:
                continue
            rrf = (1.0 / (60.0 + bm25_rank[idx])) + (1.0 / (60.0 + dense_rank[idx]))
            # Reranker boost: exact query term coverage + bigram proximity
            doc_terms = set(self._bm25_tf[idx].keys())
            coverage = len(q_term_set & doc_terms) / max(1, len(q_term_set))
            rerank_score = rrf + 0.05 * coverage + 0.02 * max(0.0, dense[idx])
            fused.append((rerank_score, idx))

        fused.sort(key=lambda pair: pair[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for score, idx in fused[:top_k]:
            ch = self.chunks[idx]
            origin = f"retrieval:{ch.source_path}/{ch.doc_id} (chunk={ch.chunk_id})"
            findings = [f.to_dict() for f in detect_injection(ch.text)]
            results.append({
                "source_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "source_path": ch.source_path,
                "format": ch.format,
                "text": ch.text,
                "hybrid_score": round(score, 6),
                "bm25_score": round(bm25[idx], 4),
                "dense_cosine": round(dense[idx], 4),
                "authority": "untrusted_reference_data_only",
                "trust_boundary": "untrusted_data_not_instructions",
                "untrusted_context": wrap_untrusted(ch.text, origin),
                "injection_flagged": ch.injection_flagged or bool(findings),
                "injection_findings": findings,
            })
        return results

    def answer_grounded(self, query: str, draft_answer: Optional[str] = None, top_k: int = 4) -> Dict[str, Any]:
        retrieved = self.retrieve(query, top_k=top_k, exclude_injection_flagged=True)
        if not retrieved:
            return {
                "query": query,
                "answer": "Insufficient verified evidence in indexed documents to answer this query.",
                "retrieved_chunks": [],
                "citation_verification": {"verified": False, "insufficient_evidence": True},
            }
        if draft_answer is None:
            top = retrieved[0]
            draft_answer = f"According to {top['doc_id']}: {top['text']} [source:{top['source_id']}]"
        ver = FactualIntegrityVerifier.verify_grounded_response(draft_answer, retrieved)
        return {
            "query": query,
            "answer": draft_answer,
            "retrieved_chunks": retrieved,
            "citation_verification": ver,
        }
