"""Playground tests for the Soren model catalog and streaming chat UI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from apps.studio import api_client

APP_PATH = Path(__file__).parents[2] / "apps" / "studio" / "app.py"


class _Response:
    def __init__(self, payload: dict, status_code: int = 200):
        self.payload = payload
        self.status_code = status_code
        self.headers = {"content-type": "application/json"}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            response._content = json.dumps(self.payload).encode("utf-8")
            raise requests.HTTPError(response=response)

    def json(self) -> dict:
        return self.payload

    def close(self) -> None:
        return None


class _StreamResponse:
    def __init__(
        self,
        lines: list[bytes],
        *,
        content_type: str = "text/event-stream",
        payload: dict | None = None,
        status_code: int = 200,
    ):
        self.lines = lines
        self.headers = {"content-type": content_type}
        self.payload = payload
        self.status_code = status_code
        self.closed = False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            response._content = json.dumps(self.payload or {}).encode("utf-8")
            raise requests.HTTPError(response=response)

    def iter_lines(self):
        return iter(self.lines)

    def json(self) -> dict:
        return self.payload or {}

    def close(self) -> None:
        self.closed = True


def _soren_entry(**overrides) -> dict:
    entry = {
        "id": "soren-1.4",
        "display_name": "Soren 1.4",
        "selectable": True,
        "status": "ready",
        "context_length": 128000,
        "parameter_count": "1.4B",
        "source": "veyra-labs",
        "revision": "2026.12.1",
        "is_local": True,
        "privacy_disclosure": "Processed locally.",
        "frontier_qualified": False,
        "supported_parameters": ["max_tokens", "temperature", "top_p"],
    }
    entry.update(overrides)
    return entry


def _run_app(monkeypatch, endpoints: dict) -> AppTest:
    def fake_get(path: str, *, timeout: float):
        value = endpoints.get(path)
        if value is not None:
            if isinstance(value, Exception):
                raise value
            return _Response(value)
        if path == "/api/health":
            return _Response({"status": "ok"})
        if path == "/api/system":
            return _Response({"model_ready": False})
        if path == "/api/checkpoints":
            return _Response({"checkpoints": []})
        raise AssertionError(f"Unexpected endpoint: {path}")

    monkeypatch.setattr(api_client, "api_get", fake_get)
    return AppTest.from_file(str(APP_PATH), default_timeout=10).run()


def _open_playground(app: AppTest) -> AppTest:
    app.radio(key="studio_section").set_value("Playground").run()
    return app


def _all_text(app: AppTest) -> str:
    values: list[str] = []
    for element_type in ("markdown", "caption", "info", "warning", "error", "subheader"):
        for element in getattr(app, element_type):
            values.append(str(element.value))
    return "\n".join(values)


def test_soren_catalog_renders_soren_details(monkeypatch) -> None:
    catalog = {
        "object": "list",
        "data": [_soren_entry()],
        "default_model_id": "soren-1.4",
    }
    app = _open_playground(_run_app(monkeypatch, {"/v1/models": catalog}))

    assert not app.exception
    assert app.selectbox(key="playground_model").options == ["Soren - Latest"]
    text = _all_text(app)
    assert "2026.12.1" in text
    assert "veyra-labs" in text
    assert "1.4B" in text
    assert "128000" in text
    assert "ready" in text
    assert "Experimental" in text
    assert "Frontier" not in text


def test_soren_without_default_is_plain_soren(monkeypatch) -> None:
    catalog = {
        "object": "list",
        "data": [_soren_entry(), {"id": "other-model", "display_name": "Other"}],
        "default_model_id": "other-model",
    }
    app = _open_playground(_run_app(monkeypatch, {"/v1/models": catalog}))

    assert not app.exception
    assert "Soren" in app.selectbox(key="playground_model").options
    assert "Soren - Latest" not in app.selectbox(key="playground_model").options


def test_soren_not_shown_when_absent_from_catalog(monkeypatch) -> None:
    catalog = {
        "object": "list",
        "data": [{"id": "veyra-prime", "display_name": "Veyra Prime"}],
        "default_model_id": "veyra-prime",
    }
    app = _open_playground(_run_app(monkeypatch, {"/v1/models": catalog}))

    assert not app.exception
    assert app.selectbox(key="playground_model").options == ["Veyra Prime"]
    assert "Soren" not in _all_text(app)


def test_non_selectable_models_are_not_offered(monkeypatch) -> None:
    catalog = {
        "object": "list",
        "data": [
            _soren_entry(selectable=False),
            {"id": "other", "display_name": "Other Model", "selectable": True},
        ],
        "default_model_id": "soren-1.4",
    }
    app = _open_playground(_run_app(monkeypatch, {"/v1/models": catalog}))

    assert not app.exception
    assert app.selectbox(key="playground_model").options == ["Other Model"]


def test_empty_model_catalog_falls_back_to_backend_selector(monkeypatch) -> None:
    endpoints = {
        "/v1/models": {"object": "list", "data": [], "default_model_id": None},
        "/v1/backends": {"data": []},
    }
    app = _open_playground(_run_app(monkeypatch, endpoints))

    assert not app.exception
    assert app.selectbox(key="playground_backend").options == ["Veyra Prime"]
    assert [box.label for box in app.selectbox] == ["Inference backend"]


def test_malformed_model_catalog_falls_back_without_crashing(monkeypatch) -> None:
    endpoints = {
        "/v1/models": {
            "data": [
                None,
                "junk",
                {"id": ""},
                {"id": 7},
                {"no_id": True},
                {"id": "  "},
            ],
            "default_model_id": "missing-model",
        },
        "/v1/backends": {"data": []},
    }
    app = _open_playground(_run_app(monkeypatch, endpoints))

    assert not app.exception
    assert app.selectbox(key="playground_backend").options == ["Veyra Prime"]
    assert [box.label for box in app.selectbox] == ["Inference backend"]
    assert any("did not report any usable models" in item.value for item in app.info)


def test_model_catalog_network_error_falls_back(monkeypatch) -> None:
    endpoints = {
        "/v1/models": requests.ConnectionError("backend offline"),
        "/v1/backends": {"data": []},
    }
    app = _open_playground(_run_app(monkeypatch, endpoints))

    assert not app.exception
    assert app.selectbox(key="playground_backend").options == ["Veyra Prime"]
    assert any(
        "Could not connect to the configured backend" in item.value
        for item in app.warning
    )


def test_chat_history_persists_across_reruns_and_reset_clears_it(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_stream(payload: dict, *, timeout: float, meta: dict | None = None):
        calls.append(payload)
        if meta is not None:
            meta["usage"] = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        yield "Hello"
        yield " there"

    monkeypatch.setattr(api_client, "chat_completions_stream", fake_stream)
    catalog = {
        "object": "list",
        "data": [_soren_entry()],
        "default_model_id": "soren-1.4",
    }
    app = _open_playground(_run_app(monkeypatch, {"/v1/models": catalog}))

    app.chat_input(key="playground_chat_input").set_value("Hi").run()

    assert not app.exception
    assert len(calls) == 1
    assert calls[0]["model"] == "soren-1.4"
    assert calls[0]["messages"] == [{"role": "user", "content": "Hi"}]
    assert 1 <= calls[0]["max_tokens"] <= 128000
    assert [message.name for message in app.chat_message] == ["user", "assistant"]
    assert any("Hello there" in item.value for item in app.markdown)
    json_nodes = [node for node in app if node.type == "json"]
    assert any(
        json.loads(node.value).get("usage", {}).get("total_tokens") == 5
        for node in json_nodes
    )

    app.run()
    assert [message.name for message in app.chat_message] == ["user", "assistant"]

    app.button(key="playground_reset_chat").click().run()


def test_chat_max_tokens_is_clamped_to_small_model_context(monkeypatch) -> None:
    """A 128-token model must not receive the 256-token UI default (HTTP 422)."""

    calls: list[dict] = []

    def fake_stream(payload: dict, *, timeout: float, meta: dict | None = None):
        calls.append(payload)
        yield "ok"

    monkeypatch.setattr(api_client, "chat_completions_stream", fake_stream)
    catalog = {
        "object": "list",
        "data": [_soren_entry(context_length=128)],
        "default_model_id": "soren-1.4",
    }
    app = _open_playground(_run_app(monkeypatch, {"/v1/models": catalog}))

    app.chat_input(key="playground_chat_input").set_value("hi").run()

    assert not app.exception
    assert len(calls) == 1
    # Prompt estimate (16 template allowance + 2 chars + 8/turn) leaves
    # 128 - 26 = 102 worst-case tokens; output must be in [1, 102].
    assert 1 <= calls[0]["max_tokens"] <= 102
    assert app.session_state["playground_messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]


def test_non_local_backend_requires_consent(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_stream(payload: dict, *, timeout: float, meta: dict | None = None):
        calls.append(payload)
        yield "answer"

    monkeypatch.setattr(api_client, "chat_completions_stream", fake_stream)
    catalog = {
        "object": "list",
        "data": [
            _soren_entry(
                is_local=False,
                privacy_disclosure="Prompts are sent to soren.example.",
            )
        ],
        "default_model_id": "soren-1.4",
    }
    app = _open_playground(_run_app(monkeypatch, {"/v1/models": catalog}))

    assert app.checkbox(key="playground_remote_consent").value is False
    app.chat_input(key="playground_chat_input").set_value("private prompt").run()

    assert not app.exception
    assert calls == []
    assert any("consent was not given" in item.value for item in app.error)

    app.checkbox(key="playground_remote_consent").check().run()
    app.chat_input(key="playground_chat_input").set_value("private prompt").run()

    assert len(calls) == 1
    assert calls[0]["messages"][-1] == {"role": "user", "content": "private prompt"}


def test_unsupported_generation_controls_are_hidden(monkeypatch) -> None:
    catalog = {
        "object": "list",
        "data": [
            _soren_entry(supported_parameters=["max_tokens", "temperature"]),
        ],
        "default_model_id": "soren-1.4",
    }
    app = _open_playground(_run_app(monkeypatch, {"/v1/models": catalog}))

    assert not app.exception
    assert app.number_input(key="playground_max_tokens")
    assert app.slider(key="playground_temperature")
    assert not [slider for slider in app.slider if slider.key == "playground_top_p"]


def test_chat_completions_stream_parses_sse_and_meta(monkeypatch) -> None:
    lines = [
        b'data: {"model":"soren-1.4","choices":[{"delta":{"role":"assistant"}}]}',
        b"",
        b": keep-alive",
        b"event: ping",
        b"data: not-json",
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}',
        b'data: {"choices":[{"delta":{"content":"lo"}}]}',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}',
        b"data: [DONE]",
        b'data: {"choices":[{"delta":{"content":"ignored"}}]}',
    ]
    response = _StreamResponse(lines)
    observed: dict = {}

    def fake_post(url, *, headers, json, timeout, stream):
        observed.update(url=url, json=json, timeout=timeout, stream=stream)
        return response

    monkeypatch.setenv("VEYRA_API_URL", "https://api.example.test")
    monkeypatch.setenv("VEYRA_API_KEY", "test-key")
    monkeypatch.setattr(api_client.requests, "post", fake_post)

    meta: dict = {}
    chunks = list(
        api_client.chat_completions_stream(
            {"model": "soren-1.4", "messages": []}, timeout=7, meta=meta
        )
    )

    assert chunks == ["Hel", "lo"]
    assert observed["url"] == "https://api.example.test/v1/chat/completions"
    assert observed["json"]["stream"] is True
    assert observed["stream"] is True
    assert meta["model"] == "soren-1.4"
    assert meta["usage"] == {"completion_tokens": 2}
    assert meta["finish_reason"] == "stop"
    assert response.closed is True


def test_chat_completions_stream_accepts_non_streaming_json(monkeypatch) -> None:
    response = _StreamResponse(
        [],
        content_type="application/json",
        payload={
            "model": "soren-1.4",
            "choices": [{"message": {"content": "whole answer"}}],
            "usage": {"total_tokens": 4},
        },
    )
    monkeypatch.setenv("VEYRA_API_URL", "https://api.example.test")
    monkeypatch.setattr(api_client.requests, "post", lambda *args, **kwargs: response)

    meta: dict = {}
    chunks = list(api_client.chat_completions_stream({"model": "soren-1.4"}, meta=meta))

    assert chunks == ["whole answer"]
    assert meta["usage"] == {"total_tokens": 4}


def test_chat_completions_stream_surfaces_backend_error_events(monkeypatch) -> None:
    lines = [b'data: {"error": {"message": "model overloaded"}}']
    response = _StreamResponse(lines)
    monkeypatch.setenv("VEYRA_API_URL", "https://api.example.test")
    monkeypatch.setattr(api_client.requests, "post", lambda *args, **kwargs: response)

    with pytest.raises(ValueError, match="model overloaded"):
        list(api_client.chat_completions_stream({"model": "soren-1.4"}))


def test_list_models_returns_catalog_payload(monkeypatch) -> None:
    catalog = {"object": "list", "data": [], "default_model_id": None}
    monkeypatch.setattr(
        api_client, "api_get", lambda path, *, timeout: _Response(catalog)
    )

    assert api_client.list_models(timeout=2) == catalog


def test_list_models_rejects_non_object_payload(monkeypatch) -> None:
    monkeypatch.setattr(
        api_client, "api_get", lambda path, *, timeout: _Response([1, 2, 3])
    )

    with pytest.raises(ValueError, match="unexpected model catalog"):
        api_client.list_models()
