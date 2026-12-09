#!/usr/bin/env python3
"""ASCEND-5 §5.5/§5.6: scoped memory isolation + attributed hybrid retrieval."""
import pytest

from ml.memory.store import MemoryStore
from ml.retrieval.engine import RetrievalEngine, chunk_text, detect_contradictions


@pytest.fixture()
def store(tmp_path):
    s = MemoryStore(tmp_path / "memory.db")
    yield s
    s.close()


def test_memory_scope_isolation(store):
    store.remember("project", "user-a", "lang", "Python")
    store.remember("project", "user-b", "lang", "Rust")
    store.remember("user", "user-a", "lang", "Go (personal)")
    assert store.get("project", "user-a", "lang").content == "Python"
    assert store.get("project", "user-b", "lang").content == "Rust"
    assert store.get("user", "user-a", "lang").content == "Go (personal)"


def test_memory_delete_and_secret_rejection(store):
    store.remember("knowledge", "u1", "fact", "The sky is blue")
    assert store.delete("knowledge", "u1", "fact") is True
    assert store.get("knowledge", "u1", "fact") is None
    with pytest.raises(ValueError):
        store.remember("user", "u1", "k", "api_key = abc123supersecret")


def test_memory_search_scoped(store):
    store.remember("project", "p1", "db", "Uses PostgreSQL for storage")
    store.remember("project", "p2", "db", "Uses Redis cache")
    hits = store.search("PostgreSQL storage", owner_id="p1")
    assert hits and hits[0]["record"]["content"].startswith("Uses PostgreSQL")


def test_retrieval_ranking_and_attribution():
    engine = RetrievalEngine()
    engine.add_document("Transformers use self attention mechanisms for sequence modelling.",
                        source="paper-a", title="Attention")
    engine.add_document("Cooking rice requires water and heat for twenty minutes.",
                        source="recipe-b", title="Rice")
    hits = engine.search("self attention sequence modelling", limit=2)
    assert hits and hits[0]["source"] == "paper-a"
    assert hits[0]["sha256"] and hits[0]["attribution"]
    assert hits[0]["provenance"].startswith("retrieved-evidence")


def test_chunking_and_contradiction_detection():
    long_text = "Sentence one here. " * 200
    chunks = chunk_text(long_text, chunk_size=200, overlap=20)
    assert len(chunks) > 3 and all(len(c) <= 210 for c in chunks)
    docs = [
        {"doc_id": "a", "text": "the system is enabled and always available for users"},
        {"doc_id": "b", "text": "the system is not enabled and never available for users"},
    ]
    findings = detect_contradictions(docs, overlap_threshold=0.3)
    assert findings, "polarity-flip pair should be flagged"
