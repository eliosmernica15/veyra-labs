import asyncio

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from services.api import main as api


def test_legacy_api_routes_require_configured_key(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "API_KEY", "test-api-key")
    monkeypatch.setattr(api, "_rate_limit_store", {})
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    monkeypatch.setattr(
        api,
        "_training_jobs",
        api.TrainingJobManager(repo_root, tmp_path / "state.sqlite3"),
    )

    requests = (
        ("get", "/api/system"),
        ("get", "/api/models"),
        ("get", "/api/checkpoints"),
        ("get", "/api/training/config"),
        ("get", "/api/training/runs"),
        ("post", "/api/training/runs"),
        ("get", "/api/evaluations"),
        ("get", "/api/training/step_10"),
        ("get", "/api/training/step_10/logs"),
        ("post", "/api/training/step_10/cancel"),
        ("post", "/api/generate"),
        ("post", "/api/evaluate"),
    )
    with TestClient(api.app) as client:
        for method, path in requests:
            response = getattr(client, method)(path)
            assert response.status_code == 401, path

        response = client.get(
            "/api/system",
            headers={"Authorization": "Bearer test-api-key"},
        )
        assert response.status_code == 200
        headers = {"Authorization": "Bearer test-api-key"}
        assert client.get("/api/training/config", headers=headers).status_code == 200
        assert client.get("/api/training/runs", headers=headers).status_code == 200
        assert client.get("/api/evaluations", headers=headers).status_code == 200
        assert client.get("/api/training/step_10", headers=headers).status_code == 404
        assert client.get("/api/training/step_10/logs", headers=headers).status_code == 404
        assert client.post("/api/training/step_10/cancel", headers=headers).status_code == 404


def test_non_loopback_server_bind_requires_api_key():
    with pytest.raises(RuntimeError, match="VEYRA_API_KEY"):
        api._validate_server_bind("0.0.0.0", None)

    api._validate_server_bind("127.0.0.1", None)
    api._validate_server_bind("0.0.0.0", "configured-key")


def test_non_loopback_request_requires_api_key(monkeypatch):
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.setattr(api, "_rate_limit_store", {})
    request = Request({
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/system",
        "query_string": b"",
        "headers": [],
        "client": ("192.0.2.1", 12345),
        "server": ("127.0.0.1", 8000),
    })

    with pytest.raises(api.HTTPException) as exc_info:
        asyncio.run(api.verify_api_key(request, authorization=None))

    assert exc_info.value.status_code == 503
