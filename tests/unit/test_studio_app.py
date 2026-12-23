import json
from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

from apps.studio import api_client


class _Response:
    def __init__(self, payload: dict, status_code: int = 200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            response._content = json.dumps(self.payload).encode("utf-8")
            raise requests.HTTPError(response=response)

    def json(self) -> dict:
        return self.payload


def test_studio_shows_ten_backend_connected_sections(monkeypatch) -> None:
    payloads = {
        "/api/health": {"status": "ok"},
        "/api/system": {"model_ready": False},
        "/api/checkpoints": {"checkpoints": []},
    }

    def fake_get(path: str, *, timeout: float):
        return _Response(payloads[path])

    monkeypatch.setattr(api_client, "api_get", fake_get)
    app_path = Path(__file__).parents[2] / "apps" / "studio" / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    assert not app.exception
    assert app.radio(key="studio_section").options == [
        "Overview",
        "Model Hub",
        "Training Lab",
        "Dataset Center",
        "Experiment Center",
        "Evaluation Center",
        "Playground",
        "Agent Lab",
        "Security Center",
        "Settings",
    ]


def test_studio_reports_backend_configuration_error(monkeypatch) -> None:
    def fake_get(path: str, *, timeout: float):
        if path == "/api/health":
            raise ValueError("VEYRA_API_URL must use HTTPS")
        return _Response({"model_ready": False, "checkpoints": []})

    monkeypatch.setattr(api_client, "api_get", fake_get)
    app_path = Path(__file__).parents[2] / "apps" / "studio" / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    assert not app.exception
    assert any("Backend configuration error" in item.value for item in app.warning)


def test_studio_renders_empty_knowledge_inventory_without_fake_success(monkeypatch) -> None:
    def fake_get(path: str, *, timeout: float):
        if path == "/api/knowledge/documents":
            return _Response({"documents": []})
        if path == "/api/health":
            return _Response({"status": "ok"})
        if path == "/api/system":
            return _Response({"model_ready": False})
        if path == "/api/checkpoints":
            return _Response({"checkpoints": []})
        raise AssertionError(f"Unexpected endpoint: {path}")

    monkeypatch.setattr(api_client, "api_get", fake_get)
    app_path = Path(__file__).parents[2] / "apps" / "studio" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    app.radio(key="studio_section").set_value("Dataset Center").run()

    assert not app.exception
    assert any("No documents have been added" in item.value for item in app.info)
    assert not app.success


def test_studio_blocks_remote_generation_without_consent(monkeypatch) -> None:
    def fake_get(path: str, *, timeout: float):
        if path == "/v1/models":
            return _Response({"object": "list", "data": [], "default_model_id": None})
        if path == "/v1/backends":
            return _Response(
                {
                    "data": [
                        {
                            "id": "remote-test",
                            "provider": "openai-compatible",
                            "model": "remote-model",
                            "is_local": False,
                            "privacy_disclosure": "Prompt is sent to remote-test.example.",
                        }
                    ]
                }
            )
        if path == "/api/health":
            return _Response({"status": "ok"})
        if path == "/api/system":
            return _Response({"model_ready": False})
        if path == "/api/checkpoints":
            return _Response({"checkpoints": []})
        raise AssertionError(f"Unexpected endpoint: {path}")

    calls = []

    def fake_post(path: str, *, timeout: float, json: dict | None = None):
        calls.append((path, json))
        raise AssertionError("Remote provider must not receive an unconfirmed prompt")

    monkeypatch.setattr(api_client, "api_get", fake_get)
    monkeypatch.setattr(api_client, "api_post", fake_post)
    app_path = Path(__file__).parents[2] / "apps" / "studio" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    app.radio(key="studio_section").set_value("Playground").run()
    app.selectbox(key="playground_backend").select("remote-test").run()
    app.text_area(key="playground_prompt").set_value("private prompt")
    app.button(key="playground_generate").click().run()

    assert not app.exception
    assert calls == []
    assert any("consent was not given" in item.value for item in app.error)


def test_studio_blocks_local_training_without_confirmation(monkeypatch) -> None:
    def fake_get(path: str, *, timeout: float):
        payloads = {
            "/api/health": {"status": "ok"},
            "/api/system": {"model_ready": False},
            "/api/checkpoints": {"checkpoints": []},
            "/api/training/config": {
                "max_steps_per_job": 100,
                "max_batch_size": 8,
                "remote_compute": False,
            },
            "/api/training/runs": {"runs": []},
        }
        return _Response(payloads[path])

    calls = []

    def fake_post(path: str, *, timeout: float, json: dict | None = None):
        calls.append((path, json))
        raise AssertionError("Training must not start without explicit confirmation")

    monkeypatch.setattr(api_client, "api_get", fake_get)
    monkeypatch.setattr(api_client, "api_post", fake_post)
    app_path = Path(__file__).parents[2] / "apps" / "studio" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    app.radio(key="studio_section").set_value("Training Lab").run()
    app.button(key="start_local_training").click().run()

    assert not app.exception
    assert calls == []
    assert any("not started" in item.value for item in app.error)


def test_studio_shows_actionable_generation_context_error(monkeypatch) -> None:
    def fake_get(path: str, *, timeout: float):
        payloads = {
            "/api/health": {"status": "ok"},
            "/api/system": {"model_ready": True},
            "/api/checkpoints": {"checkpoints": []},
            "/v1/models": {"object": "list", "data": [], "default_model_id": None},
            "/v1/backends": {"data": []},
        }
        return _Response(payloads[path])

    def fake_post(path: str, *, timeout: float, json: dict | None = None):
        assert path == "/api/generate"
        return _Response(
            {
                "detail": (
                    "Prompt (65 tokens) plus max_new_tokens (64) exceeds "
                    "checkpoint context length 128"
                )
            },
            status_code=422,
        )

    monkeypatch.setattr(api_client, "api_get", fake_get)
    monkeypatch.setattr(api_client, "api_post", fake_post)
    app_path = Path(__file__).parents[2] / "apps" / "studio" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    app.radio(key="studio_section").set_value("Playground").run()
    app.text_area(key="playground_prompt").set_value("Explain the context limit.")
    app.button(key="playground_generate").click().run()

    assert not app.exception
    assert any("exceeds checkpoint context length 128" in item.value for item in app.warning)
