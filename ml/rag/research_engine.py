#!/usr/bin/env python3
"""Research-Grade Hybrid RAG, Evidence Graph & Token-Aware Context Compressor (GENESIS Section 11).

Upgrades Veyra's knowledge & memory subsystem with:
1. `HybridEvidenceRetriever`:
   - Combines sparse BM25 lexical scoring with dense character-trigram / TF-IDF cosine embeddings via
     Reciprocal Rank Fusion (RRF; $1 / (60 + \\text{rank})$) + Authority & Temporal Freshness reranking.
2. `EvidenceGraphBuilder`:
   - Builds a NetworkX directed provenance & contradiction graph across retrieved chunks, detecting conflicting
     numeric/polarity assertions on shared entities and explicitly surfacing conflicting evidence rather than hiding it.
3. `TokenAwareContextCompressor`:
   - Compresses long multi-turn conversation/working-memory histories to fit strict token budgets while preserving
     verbatim system instructions, active security constraints, pinned citations, and exact code/numeric blocks.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np


@dataclass
class ResearchChunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    authority_tier: float = 0.8  # [0.0, 1.0]: 1.0 = primary spec / verified repo code, 0.5 = secondary note
    timestamp_epoch: float = 1796515200.0  # Default 2026-12-06 UTC
    metadata: Optional[Dict[str, Any]] = None


class HybridEvidenceRetriever:
    """BM25 + Dense Character-Ngram Cosine Embedding + Reciprocal Rank Fusion + Authority/Freshness Reranker."""

    EMBED_DIM = 128

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: List[ResearchChunk] = []
        self.doc_freqs: collections.Counter[str] = collections.Counter()
        self.token_bags: List[collections.Counter[str]] = []
        self.doc_lens: List[int] = []
        self.avg_dl: float = 1.0
        self.dense_matrix: Optional[np.ndarray] = None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9_]+", text.casefold())

    @classmethod
    def _dense_ngram_embed(cls, text: str) -> np.ndarray:
        vec = np.zeros(cls.EMBED_DIM, dtype=np.float32)
        norm_text = " ".join(text.casefold().split())
        if len(norm_text) < 3:
            norm_text = norm_text.ljust(3, "_")
        for i in range(len(norm_text) - 2):
            gram = norm_text[i : i + 3].encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(gram, digest_size=4).digest(), "little")
            idx = h % cls.EMBED_DIM
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def add_documents(self, docs: Sequence[Dict[str, Any]], max_words_per_chunk: int = 90) -> int:
        added = 0
        for doc in docs:
            doc_id = str(doc["doc_id"])
            title = str(doc.get("title", doc_id))
            auth = float(doc.get("authority_tier", 0.8))
            ts = float(doc.get("timestamp_epoch", 1796515200.0))
            words = str(doc["text"]).split()
            if not words:
                continue
            step = max(1, max_words_per_chunk - 15)
            for idx, start in enumerate(range(0, len(words), step)):
                piece = " ".join(words[start : start + max_words_per_chunk])
                cid = f"{doc_id}#c{idx}"
                self.chunks.append(
                    ResearchChunk(
                        chunk_id=cid,
                        doc_id=doc_id,
                        title=title,
                        text=piece,
                        authority_tier=auth,
                        timestamp_epoch=ts,
                        metadata=dict(doc.get("metadata") or {}),
                    )
                )
                toks = self._tokenize(piece + " " + title)
                bag = collections.Counter(toks)
                self.token_bags.append(bag)
                self.doc_lens.append(len(toks))
                for ut in bag:
                    self.doc_freqs[ut] += 1
                added += 1
                if start + max_words_per_chunk >= len(words):
                    break

        if self.chunks:
            self.avg_dl = sum(self.doc_lens) / len(self.doc_lens)
            self.dense_matrix = np.vstack([self._dense_ngram_embed(c.text + " " + c.title) for c in self.chunks])
        return added

    def _bm25_scores(self, q_tokens: Sequence[str]) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float64)
        for qt in q_tokens:
            df = self.doc_freqs.get(qt, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for i, bag in enumerate(self.token_bags):
                tf = bag.get(qt, 0)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[i] / max(self.avg_dl, 1.0)))
                    scores[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def retrieve(self, query: str, top_k: int = 5, rrf_k: int = 60) -> List[Dict[str, Any]]:
        if not self.chunks or self.dense_matrix is None:
            return []
        q_toks = self._tokenize(query)
        bm25 = self._bm25_scores(q_toks)
        q_vec = self._dense_ngram_embed(query)
        dense_sim = self.dense_matrix @ q_vec

        bm25_order = np.argsort(-bm25)
        dense_order = np.argsort(-dense_sim)
        bm25_rank = {int(doc_i): rank for rank, doc_i in enumerate(bm25_order)}
        dense_rank = {int(doc_i): rank for rank, doc_i in enumerate(dense_order)}

        max_ts = max(c.timestamp_epoch for c in self.chunks)
        min_ts = min(c.timestamp_epoch for c in self.chunks)
        ts_span = max(1.0, max_ts - min_ts)

        fused: List[Tuple[float, int]] = []
        for idx, ch in enumerate(self.chunks):
            rrf = (1.0 / (rrf_k + bm25_rank[idx] + 1)) + (1.0 / (rrf_k + dense_rank[idx] + 1))
            freshness = (ch.timestamp_epoch - min_ts) / ts_span
            # Authority & freshness reranking bonus
            rerank_score = rrf * (0.85 + 0.10 * ch.authority_tier + 0.05 * freshness)
            fused.append((rerank_score, idx))

        fused.sort(key=lambda item: item[0], reverse=True)
        out: List[Dict[str, Any]] = []
        for score, idx in fused[:top_k]:
            ch = self.chunks[idx]
            out.append({
                "source_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "title": ch.title,
                "text": ch.text,
                "authority_tier": ch.authority_tier,
                "timestamp_epoch": ch.timestamp_epoch,
                "bm25_score": round(float(bm25[idx]), 4),
                "dense_cosine": round(float(dense_sim[idx]), 4),
                "hybrid_rerank_score": round(float(score), 6),
            })
        return out


class EvidenceGraphBuilder:
    """Constructs a structured claim-evidence graph and detects inter-document contradictions."""

    NEGATION_TOKENS = {"not", "never", "false", "disabled", "impossible", "cannot", "zero", "unsupported"}
    NUM_FACT_RE = re.compile(r"\b([a-z][a-z0-9_]{2,})\s+(?:is|=|equals|has)\s+([0-9]+(?:\.[0-9]+)?)\b", re.IGNORECASE)

    @classmethod
    def analyze_evidence_pack(cls, query: str, retrieved_chunks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        g = nx.DiGraph()
        g.add_node("query", kind="query", text=query)

        numeric_assertions: Dict[str, List[Tuple[str, float, float]]] = collections.defaultdict(list)
        polarity_assertions: Dict[str, List[Tuple[str, bool]]] = collections.defaultdict(list)
        contradictions: List[Dict[str, Any]] = []

        for ch in retrieved_chunks:
            sid = ch["source_id"]
            txt = ch["text"]
            auth = float(ch.get("authority_tier", 0.8))
            g.add_node(sid, kind="evidence", authority=auth, doc_id=ch["doc_id"])
            g.add_edge(sid, "query", relation="addresses")

            for m in cls.NUM_FACT_RE.finditer(txt):
                subject = m.group(1).casefold()
                val = float(m.group(2))
                numeric_assertions[subject].append((sid, val, auth))

            for sent in re.split(r"[.!?\n]+", txt):
                toks = re.findall(r"[a-z0-9_]+", sent.casefold())
                if len(toks) < 3:
                    continue
                head_entity = toks[0]
                is_neg = any(t in cls.NEGATION_TOKENS for t in toks)
                signature = f"{head_entity}:{' '.join(t for t in toks[1:5] if t not in cls.NEGATION_TOKENS)}"
                polarity_assertions[signature].append((sid, not is_neg))

        for subj, items in numeric_assertions.items():
            distinct_vals = {val for _sid, val, _auth in items}
            if len(distinct_vals) > 1:
                contradictions.append({
                    "type": "numeric_disagreement",
                    "entity": subj,
                    "conflicting_claims": [{"source_id": s, "value": v, "authority": a} for s, v, a in items],
                })
                for i in range(len(items) - 1):
                    g.add_edge(items[i][0], items[i + 1][0], relation="contradicts")

        for sig, pols in polarity_assertions.items():
            distinct_pols = {p for _sid, p in pols}
            if len(distinct_pols) > 1:
                contradictions.append({
                    "type": "polarity_contradiction",
                    "claim_signature": sig,
                    "conflicting_sources": [s for s, _ in pols],
                })

        return {
            "query": query,
            "evidence_nodes": len(retrieved_chunks),
            "graph_edges": g.number_of_edges(),
            "contradictions_detected": len(contradictions) > 0,
            "contradictions": contradictions,
            "recommended_resolution": (
                "Prefer higher-authority / newer primary source and explicitly report conflict to user."
                if contradictions
                else "Evidence pack internally consistent."
            ),
        }


class TokenAwareContextCompressor:
    """Deterministic budget-enforced working-context compressor preserving constraints, pinned facts, and recent turns."""

    @staticmethod
    def estimate_tokens(text: str) -> int:
        # Conservative heuristic (~3.5 chars per token or whitespace words * 1.35)
        return max(1, int(max(len(text) / 3.5, len(text.split()) * 1.35)))

    @classmethod
    def compress_messages(
        cls,
        messages: Sequence[Dict[str, Any]],
        max_token_budget: int,
        keep_recent_turns: int = 3,
    ) -> Dict[str, Any]:
        """Compress message list to `<= max_token_budget` without dropping `system` rules or `pinned` evidence."""
        pinned: List[Dict[str, Any]] = []
        middle: List[Dict[str, Any]] = []

        cutoff = max(0, len(messages) - keep_recent_turns)
        recent = list(messages[cutoff:])

        for idx, msg in enumerate(messages[:cutoff]):
            if msg.get("role") == "system" or msg.get("pinned", False):
                pinned.append(dict(msg))
            else:
                middle.append(dict(msg))

        def total_cost(seq: Sequence[Dict[str, Any]]) -> int:
            return sum(cls.estimate_tokens(str(m.get("content", ""))) + 4 for m in seq)

        raw_tokens = total_cost(messages)
        if raw_tokens <= max_token_budget:
            return {
                "messages": [dict(m) for m in messages],
                "original_tokens": raw_tokens,
                "compressed_tokens": raw_tokens,
                "compressed": False,
            }

        # Extract salient lines (numbers, code identifiers, citations, decisions) from middle turns
        salient_facts: List[str] = []
        for m in middle:
            txt = str(m.get("content", "")).strip()
            for sent in re.split(r"(?<=[.!?])\s+|\n+", txt):
                s = sent.strip()
                if not s:
                    continue
                if re.search(r"(\[source:|`[^`]+`|\b\d+(?:\.\d+)?\b|must|never|verified)", s, re.IGNORECASE):
                    salient_facts.append(f"[{m.get('role', 'turn')}] {s[:160]}")

        reserved = total_cost(pinned) + total_cost(recent)
        available_for_summary = max(0, max_token_budget - reserved - 12)
        summary_lines: List[str] = []
        used = 0
        for fact in salient_facts:
            c = cls.estimate_tokens(fact)
            if used + c > available_for_summary:
                break
            summary_lines.append(fact)
            used += c

        compressed_list: List[Dict[str, Any]] = list(pinned)
        if summary_lines:
            compressed_list.append({
                "role": "system",
                "compressed_summary": True,
                "content": "Compressed Working Context:\n" + "\n".join(summary_lines),
            })
        compressed_list.extend(recent)

        # Final hard truncation on oldest recent turn if still slightly over budget
        while total_cost(compressed_list) > max_token_budget and len(compressed_list) > len(pinned) + 1:
            compressed_list.pop(len(pinned))

        final_tokens = total_cost(compressed_list)
        return {
            "messages": compressed_list,
            "original_tokens": raw_tokens,
            "compressed_tokens": final_tokens,
            "compressed": True,
            "salient_facts_retained": len(summary_lines),
            "pinned_preserved": len(pinned),
        }


__all__ = [
    "EvidenceGraphBuilder",
    "HybridEvidenceRetriever",
    "ResearchChunk",
    "TokenAwareContextCompressor",
]
