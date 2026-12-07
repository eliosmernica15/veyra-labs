import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.api import backends
from services.api.backend_routes import build_backend_router


class _Response:
    status_code = 200

    def __init__(self) -> None:
        self.closed = False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, *, chunk_size: int):
        yield json.dumps({"choices": [{"message": {"content": "external answer"}}]}).encode()

    def close(self) -> None:
        self.closed = True


def _client() -> TestClient:
    app = FastAPI()

    async def authenticated() -> str:
        return "request-id"

    app.include_router(build_backend_router(authenticated))
    return TestClient(app)


def _configure(monkeypatch, base_url: str) -> None:
    monkeypatch.setenv("VEYRA_OPENAI_COMPATIBLE_URL", base_url)
    monkeypatch.setenv("VEYRA_OPENAI_COMPATIBLE_MODEL", "configured-model")


def test_remote_backend_requires_explicit_data_transfer_confirmation(monkeypatch) -> None:
    _configure(monkeypatch, "https://provider.example/v1")
    calls = []
    monkeypatch.setattr(
        backends.requests,
        "post",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    client = _client()

    response = client.post(
        "/v1/backends/openai-compatible/completions",
        json={"prompt": "private source"},
    )

    assert response.status_code == 409
    assert "confirm_remote_data_transfer" in response.json()["detail"]
    assert calls == []


def test_remote_backend_returns_provider_identity_and_disclosure(monkeypatch) -> None:
    _configure(monkeypatch, "https://provider.example/v1")
    response = _Response()
    monkeypatch.setattr(backends.requests, "post", lambda *args, **kwargs: response)
    client = _client()

    result = client.post(
        "/v1/backends/openai-compatible/completions",
        json={"prompt": "question", "confirm_remote_data_transfer": True},
    )

    assert result.status_code == 200
    body = result.json()
    assert body["model"] == "configured-model"
    assert body["backend"]["provider"] == "openai-compatible"
    assert body["backend"]["is_local"] is False
    assert "provider.example" in body["backend"]["privacy_disclosure"]
    assert body["usage"] is None
    assert response.closed


def test_local_backend_does_not_require_remote_transfer_confirmation(monkeypatch) -> None:
    _configure(monkeypatch, "http://127.0.0.1:8080/v1")
    monkeypatch.setattr(backends.requests, "post", lambda *args, **kwargs: _Response())

    result = _client().post(
        "/v1/backends/openai-compatible/completions",
        json={"prompt": "question"},
    )

    assert result.status_code == 200
    assert result.json()["backend"]["is_local"] is True


def test_backend_catalog_is_empty_when_optional_backend_is_not_configured(monkeypatch) -> None:
    monkeypatch.delenv("VEYRA_OPENAI_COMPATIBLE_URL", raising=False)

    result = _client().get("/v1/backends")

    assert result.status_code == 200
    assert result.json() == {"object": "list", "data": []}
