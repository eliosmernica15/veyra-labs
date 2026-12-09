from fastapi import FastAPI
from fastapi.testclient import TestClient

from ml.retrieval import LocalDocumentIndex
from services.api import knowledge
from services.api.knowledge import build_knowledge_router


def _client(tmp_path) -> TestClient:
    app = FastAPI()

    async def authenticated() -> str:
        return "request-id"

    app.include_router(
        build_knowledge_router(
            authenticated,
            index=LocalDocumentIndex(tmp_path / "knowledge.sqlite3"),
        )
    )
    return TestClient(app)


def _payload(source_id: str = "doc-1") -> dict:
    return {
        "source_id": source_id,
        "title": f"Guide {source_id}",
        "source_uri": f"local://{source_id}",
        "license": "CC-BY-4.0",
        "source_version": "v1",
        "category": "technical",
        "text": "Verified source explains transformer key value caching.",
    }


def test_knowledge_api_requires_review_before_search_and_returns_attribution(tmp_path) -> None:
    client = _client(tmp_path)
    added = client.post("/api/knowledge/documents", json=_payload())

    assert added.status_code == 201
    assert added.json()["chunk_count"] == 1
    assert client.get("/api/knowledge/search", params={"q": "transformer caching"}).json() == {
        "results": [],
        "retrieval_used": False,
        "verification_status": "retrieved_unverified",
    }

    reviewed = client.post(
        "/api/knowledge/documents/doc-1/review",
        json={"review_status": "approved"},
    )
    assert reviewed.status_code == 200
    response = client.get("/api/knowledge/search", params={"q": "transformer caching"})
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert response.json()["verification_status"] == "retrieved_unverified"
    assert result["source_id"] == "doc-1"
    assert result["license"] == "CC-BY-4.0"


def test_knowledge_api_rejects_extra_ingest_fields_and_bounds_search(tmp_path) -> None:
    client = _client(tmp_path)

    assert client.post(
        "/api/knowledge/documents",
        json={**_payload(), "unexpected": True},
    ).status_code == 422
    assert client.get(
        "/api/knowledge/search",
        params={"q": "term", "limit": 51},
    ).status_code == 422


def test_knowledge_api_review_and_delete_missing_document_return_not_found(tmp_path) -> None:
    client = _client(tmp_path)

    assert client.post(
        "/api/knowledge/documents/missing/review",
        json={"review_status": "approved"},
    ).status_code == 404
    assert client.delete("/api/knowledge/documents/missing").status_code == 404


def test_retrieval_indexes_are_separate_per_tenant(tmp_path, monkeypatch):
    monkeypatch.setattr(knowledge, "_INDEX_PATH", tmp_path / "shared.sqlite3")
    knowledge._tenant_index.cache_clear()
    try:
        knowledge._tenant_index("tenant-alpha").add_document(
            source_id="guide",
            title="Alpha guide",
            source_uri="local://alpha",
            license="CC0",
            source_version="1",
            category="docs",
            text="tenant alpha private vocabulary",
            review_status="approved",
        )

        assert knowledge.search_approved_documents(
            "private vocabulary",
            tenant_id="tenant-alpha",
        )
        assert not knowledge.search_approved_documents(
            "private vocabulary",
            tenant_id="tenant-beta",
        )
    finally:
        knowledge._tenant_index.cache_clear()
