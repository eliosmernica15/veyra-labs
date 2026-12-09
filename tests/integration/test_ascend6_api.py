"""Focused API integration regressions for routed provenance and consent."""
import base64
import hashlib

import pytest
from fastapi.testclient import TestClient

import services.api.main as api


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.setattr(api, "RATE_LIMIT_REQUESTS", 1000)
    monkeypatch.setenv("VEYRA_MEMORY_DB", str(tmp_path / "memory.db"))
    monkeypatch.setenv("VEYRA_PLAN_CHECKPOINT_DIR", str(tmp_path / "plans"))
    api._rate_limit_store.clear()
    with TestClient(api.app) as c:
        yield c


def test_chat_routes_the_path_that_actually_ran(client):
    arithmetic = client.post("/api/chat", json={"prompt": "What is 847 x 936?"}).json()
    assert arithmetic["answer"] == "792792" and arithmetic["channel"] == "tool-assisted"
    assert arithmetic["route"]["executed_primary"] == "veyra-math-tool"
    science = client.post("/api/chat", json={"prompt": "convert 100 km/h to m/s"}).json()
    assert science["result"]["result"] == pytest.approx(27.7777777778)
    assert science["route"]["executed_primary"] == "veyra-science-tool"
    vision = client.post("/api/chat", json={"prompt": "describe this image"}).json()
    assert vision["channel"] == "none" and vision["result"]["status"] == "needs_input"
    mesh = client.post("/api/chat", json={"prompt": "generate a 3D sphere mesh"}).json()
    assert mesh["result"]["primitive"] == "sphere" and mesh["route"]["executed_primary"] == "veyra-spatial-tool"


def test_science_and_spatial_scripts_match_input(client):
    invalid = client.post("/api/science/compute", json={"operation": "distance_2d", "params": {"p1": [1], "p2": [2, 3]}})
    assert invalid.status_code == 400
    sphere = client.post("/api/spatial/scripts", json={"primitive": "sphere", "size": 3})
    assert sphere.status_code == 200
    out = sphere.json()
    assert out["primitive"] == "sphere" and "sphere(3.0)" in out["cadquery_python"]
    assert "sphere" in out["blender_python"] and "bpy.data.objects.remove" not in out["blender_python"]
    assert client.post("/api/spatial/scripts", json={"primitive": "unknown"}).status_code == 422
    exported = client.post("/api/spatial/export", json={"primitive": "cube", "size": 2, "format": "glb"}).json()
    content = base64.b64decode(exported["content_base64"])
    assert hashlib.sha256(content).hexdigest() == exported["sha256"]
    assert exported["roundtrip_validation"]["valid"] is True


def test_memory_consent_ownership_restore_and_optional_key(client, monkeypatch):
    payload = {"scope": "user", "owner_id": "alice", "key": "preference", "content": "blue"}
    assert client.post("/api/memory", json=payload).status_code == 400
    assert client.post("/api/memory", json={**payload, "consent": True}).status_code == 200
    assert client.get("/api/memory", params={"owner_id": "bob"}).json()["records"] == []
    assert client.get("/api/memory", params={"owner_id": ""}).status_code == 422
    assert len(client.get("/api/memory", params={"owner_id": "alice"}).json()["records"]) == 1
    assert client.delete("/api/memory", params={"scope": "user", "owner_id": "alice", "key": "preference"}).json()["deleted"]
    assert client.get("/api/memory", params={"owner_id": "alice"}).json()["records"] == []
    monkeypatch.setattr(api, "API_KEY", "test-key")
    assert client.post("/api/chat", json={"prompt": "hello"}).status_code == 401
    assert client.get("/api/memory").status_code == 401
    assert client.get("/api/memory", headers={"Authorization": "Bearer test-key"}).status_code == 200


def test_checkpoint_is_opt_in_and_resume_requires_confirmation(client):
    result = client.post("/api/orchestrator/run", json={"goal": "What is 12 x 13?", "checkpoint": True})
    assert result.status_code == 200
    data = result.json()
    assert data["plan"]["status"] == "completed" and data["checkpoints"]
    name = data["checkpoints"][-1]
    assert client.post("/api/orchestrator/resume", json={"checkpoint_id": name}).status_code == 400
    resumed = client.post("/api/orchestrator/resume", json={"checkpoint_id": name, "confirm_resume": True})
    assert resumed.status_code == 200 and resumed.json()["plan"]["status"] == "completed"
    assert client.post("/api/orchestrator/resume", json={"checkpoint_id": "../x", "confirm_resume": True}).status_code == 400
    assert client.post("/api/orchestrator/run", json={"goal": "password=secretvalue", "checkpoint": True}).status_code == 400


def test_spatial_and_cad_reject_unsafe_numeric_coercion(client):
    assert client.post("/api/spatial/mesh", json={"primitive": "cube", "size": 1e-30}).status_code == 422
    response = client.post("/api/cad/build", json={"kind": "box", "params": {"length": True, "width": 2, "height": 1}})
    assert response.status_code == 400


def test_memory_routes_are_owner_and_user_scoped_and_resume_requeries(client):
    for scope, owner, content in [("user", "alice", "blue color"),
                                  ("project", "alice", "project color"),
                                  ("user", "bob", "green color")]:
        response = client.post("/api/memory", json={"scope": scope, "owner_id": owner,
                                                     "key": "color", "content": content, "consent": True})
        assert response.status_code == 200
    chat = client.post("/api/chat", json={"prompt": "recall my color", "owner_id": "alice"}).json()
    assert chat["channel"] == "memory" and chat["answer"] == "blue color"
    assert len(chat["result"]["hits"]) == 1
    first = client.post("/api/orchestrator/run", json={"goal": "recall my color", "owner_id": "alice", "checkpoint": True})
    assert first.status_code == 200
    data = first.json()
    assert [h["record"]["content"] for h in data["results"]["t1"]["hits"]] == ["blue color"]
    resumed = client.post("/api/orchestrator/resume", json={"checkpoint_id": data["checkpoints"][-1],
                                                           "confirm_resume": True, "owner_id": "bob"})
    assert resumed.status_code == 200
    assert [h["record"]["content"] for h in resumed.json()["results"]["t1"]["hits"]] == ["green color"]
    assert client.post("/api/orchestrator/run", json={"goal": "recall my color", "owner_id": ""}).status_code == 422


def test_extreme_algebra_is_rejected_instead_of_crashing(client):
    response = client.post("/api/math/solve", json={"text": "Solve " + "9" * 350 + "x + 1 = 0"})
    assert response.status_code == 400


def test_retrieval_ingest_citations_and_validation(client, monkeypatch):
    from ml.retrieval.engine import RetrievalEngine
    monkeypatch.setattr(api, "_retrieval_engine", RetrievalEngine())
    source_text = ("  Astronomy source describes starlight and telescopes. " * 35) + "final unique quasar observation"
    response = client.post("/api/retrieval/ingest", json={"text": source_text, "source": "notes-1", "title": "Notes"})
    assert response.status_code == 200
    data = response.json()
    assert data["ingested_chunks"] > 1 and len(set(data["doc_ids"])) == data["ingested_chunks"]
    search = client.post("/api/retrieval/search", json={"query": "unique quasar observation"})
    assert search.status_code == 200
    hit = search.json()["hits"][0]
    citation = hit["citation"]
    assert citation["source_sha256"] == hashlib.sha256(source_text.encode()).hexdigest()
    assert source_text[citation["start"]:citation["end"]].startswith(hit["text"])
    assert hit["source"] == "notes-1" and hit["provenance"].startswith("retrieved-evidence")
    for text in [123, " ", "x" * 200001]:
        assert client.post("/api/retrieval/ingest", json={"text": text}).status_code == 422
    for query in [None, " ", "x" * 4001]:
        assert client.post("/api/retrieval/search", json={"query": query}).status_code == 422
    for limit in [0, 51, True, "5", -1]:
        assert client.post("/api/retrieval/search", json={"query": "quasar", "limit": limit}).status_code == 422
