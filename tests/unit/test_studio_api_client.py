from __future__ import annotations

import pytest

from apps.studio import api_client


def test_api_get_uses_configured_url_and_environment_key(monkeypatch):
    observed = {}

    def fake_get(url, *, headers, timeout):
        observed.update(url=url, headers=headers, timeout=timeout)
        return object()

    monkeypatch.setenv("VEYRA_API_URL", "https://api.example.test/v1/")
    monkeypatch.setenv("VEYRA_API_KEY", "test-key")
    monkeypatch.setattr(api_client.requests, "get", fake_get)

    response = api_client.api_get("/api/system", timeout=4)

    assert observed == {
        "url": "https://api.example.test/v1/api/system",
        "headers": {"Authorization": "Bearer test-key"},
        "timeout": 4,
    }


def test_api_get_uses_streamlit_secret_when_environment_key_is_missing(monkeypatch):
    observed = {}

    def fake_get(url, *, headers, timeout):
        observed.update(url=url, headers=headers)
        return object()

    monkeypatch.setenv("VEYRA_API_URL", "https://api.example.test")
    monkeypatch.delenv("VEYRA_API_KEY", raising=False)
    monkeypatch.setattr(api_client, "_read_secret_api_key", lambda: "secret-key")
    monkeypatch.setattr(api_client.requests, "get", fake_get)

    api_client.api_get("api/system", timeout=3)

    assert observed["headers"] == {"Authorization": "Bearer secret-key"}


def test_api_post_sends_bearer_key_and_json_payload(monkeypatch):
    observed = {}

    def fake_post(url, *, headers, json, timeout):
        observed.update(url=url, headers=headers, json=json, timeout=timeout)
        return object()

    monkeypatch.setenv("VEYRA_API_URL", "https://api.example.test")
    monkeypatch.setenv("VEYRA_API_KEY", "test-key")
    monkeypatch.setattr(api_client.requests, "post", fake_post)
    payload = {"prompt": "hello", "max_new_tokens": 2}

    api_client.api_post("/api/generate", json=payload, timeout=5)

    assert observed == {
        "url": "https://api.example.test/api/generate",
        "headers": {"Authorization": "Bearer test-key"},
        "json": payload,
        "timeout": 5,
    }


def test_api_key_is_not_sent_over_remote_http(monkeypatch):
    monkeypatch.setenv("VEYRA_API_URL", "http://api.example.test")
    monkeypatch.setenv("VEYRA_API_KEY", "test-key")

    with pytest.raises(ValueError, match="must use HTTPS"):
        api_client.api_get("api/system", timeout=3)


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8000", "http://localhost:8000", "http://[::1]:8000"],
)
def test_loopback_http_is_allowed_with_api_key(monkeypatch, url):
    monkeypatch.setenv("VEYRA_API_KEY", "local-key")

    assert api_client._headers(url) == {"Authorization": "Bearer local-key"}


def test_missing_secret_file_is_supported(monkeypatch):
    monkeypatch.delenv("VEYRA_API_KEY", raising=False)
    monkeypatch.setattr(api_client, "_read_secret_api_key", lambda: None)

    assert api_client._headers("http://127.0.0.1:8000") == {}
