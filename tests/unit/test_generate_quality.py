#!/usr/bin/env python3
"""Local generate quality helpers and backend registration smoke."""
from __future__ import annotations

from fastapi.testclient import TestClient

from services.api.main import app, detect_repetition_collapse


def test_detect_repetition_collapse_flags_repeated_tokens():
    ok = detect_repetition_collapse("The quick brown fox jumps over the lazy dog near water")
    assert ok["collapsed"] is False
    bad = detect_repetition_collapse("figure figure figure figure figure figure figure figure figure figure figure figure")
    assert bad["collapsed"] is True
    assert bad["dominant"] == "figure"


def test_backends_route_returns_empty_catalog_by_default(monkeypatch):
    monkeypatch.delenv("VEYRA_OPENAI_COMPATIBLE_URL", raising=False)
    monkeypatch.setenv("VEYRA_DISABLE_OLLAMA_AUTODISCOVER", "1")
    client = TestClient(app)
    response = client.get("/v1/backends")
    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": []}


def test_generate_prefers_openai_compatible_backend(monkeypatch):
    monkeypatch.setenv("VEYRA_OPENAI_COMPATIBLE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("VEYRA_OPENAI_COMPATIBLE_MODEL", "veyra")
    monkeypatch.setenv("VEYRA_OPENAI_COMPATIBLE_ID", "ollama-local")

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            return None

        def iter_content(self, *, chunk_size: int):
            import json

            yield json.dumps({"choices": [{"message": {"content": "hello from backend"}}]}).encode()

        def close(self):
            return None

    monkeypatch.setattr(
        "services.api.backends.requests.post",
        lambda *args, **kwargs: _Resp(),
    )
    client = TestClient(app)
    response = client.post(
        "/api/generate",
        json={"prompt": "hi", "max_new_tokens": 16, "temperature": 0.5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["output"] == "hello from backend"
    assert body["model_tier"] == "quantized_or_frontier"
    assert body["backend"]["model"] == "veyra"


def test_knowledge_documents_route_is_registered():
    client = TestClient(app)
    response = client.get("/api/knowledge/documents")
    assert response.status_code == 200
    assert isinstance(response.json()["documents"], list)
