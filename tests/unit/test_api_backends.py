import json

import pytest
import requests

from services.api.backends import (
    BackendError,
    OpenAICompatibleBackend,
    configured_openai_compatible_backend,
    discover_ollama_backend,
    _pick_ollama_model,
)


class _Response:
    def __init__(self, body: bytes, status_code: int = 200):
        self.body = body
        self.status_code = status_code
        self.closed = False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, *, chunk_size: int):
        assert chunk_size == 64 * 1024
        yield self.body

    def close(self) -> None:
        self.closed = True


def test_backend_posts_to_configured_chat_endpoint_and_returns_identity(monkeypatch) -> None:
    response = _Response(
        json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode()
    )
    captured: dict = {}

    def fake_post(url: str, **kwargs):
        captured.update(url=url, **kwargs)
        return response

    monkeypatch.setattr("services.api.backends.requests.post", fake_post)
    backend = OpenAICompatibleBackend(
        backend_id="local-model",
        base_url="http://127.0.0.1:8000/v1/",
        model="local-instruct",
        api_key="local-key",
    )

    result = backend.generate("prompt", max_tokens=8, temperature=0.5)

    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer local-key"
    assert captured["allow_redirects"] is False
    assert captured["json"]["model"] == "local-instruct"
    assert result["backend_id"] == "local-model"
    assert result["model"] == "local-instruct"
    assert result["is_local"] is True
    assert result["output"] == "hello"
    assert response.closed


@pytest.mark.parametrize(
    "base_url",
    [
        "http://remote.example/v1",
        "https://user:password@remote.example/v1",
        "https://remote.example/v1?token=secret",
    ],
)
def test_backend_rejects_insecure_or_credential_bearing_remote_urls(base_url: str) -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleBackend(
            backend_id="remote-model",
            base_url=base_url,
            model="model",
        )


def test_backend_requires_explicit_model_configuration(monkeypatch) -> None:
    monkeypatch.setenv("VEYRA_OPENAI_COMPATIBLE_URL", "http://localhost:8000")
    monkeypatch.delenv("VEYRA_OPENAI_COMPATIBLE_MODEL", raising=False)

    with pytest.raises(ValueError, match="VEYRA_OPENAI_COMPATIBLE_MODEL"):
        configured_openai_compatible_backend()


def test_pick_ollama_model_prefers_mac_friendly_instruct() -> None:
    assert (
        _pick_ollama_model(["tinyllama:latest", "qwen2.5:7b", "phi3:mini"])
        == "qwen2.5:7b"
    )
    assert _pick_ollama_model(["qwen2.5:7b", "veyra"]) == "veyra"


def test_discover_ollama_backend_when_loopback_has_models(monkeypatch) -> None:
    monkeypatch.delenv("VEYRA_OPENAI_COMPATIBLE_URL", raising=False)
    monkeypatch.delenv("VEYRA_DISABLE_OLLAMA_AUTODISCOVER", raising=False)
    monkeypatch.setattr(
        "services.api.backends._ollama_installed_models",
        lambda *args, **kwargs: ["llama3.2:3b", "qwen2.5:7b", "veyra"],
    )
    backend = discover_ollama_backend()
    assert backend is not None
    assert backend.identity.backend_id == "ollama-local"
    assert backend.identity.model == "veyra"
    assert backend.identity.is_local is True


def test_backend_rejects_oversized_response(monkeypatch) -> None:
    response = _Response(b"x" * 1_000_001)
    monkeypatch.setattr("services.api.backends.requests.post", lambda *args, **kwargs: response)
    backend = OpenAICompatibleBackend(
        backend_id="local-model",
        base_url="http://localhost:8000",
        model="model",
    )

    with pytest.raises(BackendError, match="size limit"):
        backend.generate("prompt", max_tokens=8, temperature=0.5)
    assert response.closed


def test_backend_does_not_expose_provider_error_body(monkeypatch) -> None:
    provider_response = requests.Response()
    provider_response.status_code = 503

    class ErrorResponse(_Response):
        def raise_for_status(self) -> None:
            raise requests.HTTPError("sensitive provider response", response=provider_response)

    monkeypatch.setattr(
        "services.api.backends.requests.post",
        lambda *args, **kwargs: ErrorResponse(b"", status_code=503),
    )
    backend = OpenAICompatibleBackend(
        backend_id="remote-model",
        base_url="https://models.example/v1",
        model="model",
    )

    with pytest.raises(BackendError, match="HTTP 503") as error:
        backend.generate("prompt", max_tokens=8, temperature=0.5)
    assert "sensitive provider response" not in str(error.value)
