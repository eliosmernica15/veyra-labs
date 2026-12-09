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


def test_chunk_citations_recover_exact_original_text_and_ids_are_stable():
    import hashlib
    engine = RetrievalEngine()
    text = ("  Café analytical astronomy and starlight.  " * 20) + "last unique evidence"
    chunks = engine.add_chunks(text, source="source-a", title="Research", doc_id="parent",
                               chunk_size=150, overlap=30)
    assert len(chunks) > 1
    assert len({doc.doc_id for doc in chunks}) == len(chunks)
    assert [doc.doc_id for doc in engine.add_chunks(text, source="source-a", title="Research",
            doc_id="parent", chunk_size=150, overlap=30)] == [doc.doc_id for doc in chunks]
    assert engine.stats()["documents"] == len(chunks)
    for chunk in chunks:
        citation = chunk.metadata["citation"]
        assert citation["parent_id"] == "parent"
        assert citation["source_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert citation["offset_unit"] == "unicode_codepoints"
        assert text[citation["start"]:citation["end"]] == chunk.text
    hits = engine.search("unique evidence")
    assert hits and hits[0]["citation"]["source_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert text[hits[0]["citation"]["start"]:hits[0]["citation"]["end"]].startswith(hits[0]["text"])


def test_chunk_ids_distinguish_repeated_text_and_revisions():
    engine = RetrievalEngine()
    text = "word " * 120
    first = engine.add_chunks(text, doc_id="doc", chunk_size=50, overlap=0)
    second = engine.add_chunks(text + "revision", doc_id="doc", chunk_size=50, overlap=0)
    assert len({doc.doc_id for doc in first}) == len(first)
    assert set(d.doc_id for d in first).isdisjoint(d.doc_id for d in second)


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (10, 10), (10, -1), (True, 0), (10, True)])
def test_chunk_rejects_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=size, overlap=overlap)


def test_index_does_not_mutate_when_embedding_fails():
    def fail(_):
        raise RuntimeError("embedding unavailable")
    engine = RetrievalEngine(embed_fn=fail)
    with pytest.raises(RuntimeError):
        engine.add_document("private evidence")
    assert engine.stats()["documents"] == 0
    assert not engine._df and not engine._tokens


def test_document_ids_cover_full_text_and_explicit_conflicts_fail_closed():
    engine = RetrievalEngine()
    a = engine.add_document("x" * 2048 + "first", source="same")
    b = engine.add_document("x" * 2048 + "second", source="same")
    assert a.doc_id != b.doc_id
    engine.add_document("original", source="a", doc_id="fixed")
    with pytest.raises(ValueError):
        engine.add_document("different", source="a", doc_id="fixed")
    with pytest.raises(ValueError):
        engine.add_document("original", source="b", doc_id="fixed")
