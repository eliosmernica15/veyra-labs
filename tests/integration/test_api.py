#!/usr/bin/env python3
"""Integration tests for FastAPI backend."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, "services/api")
import main as api


client = TestClient(api.app)


class FakeTokenizer:
    def __init__(self):
        self.ids = {word: index for index, word in enumerate(["hello", "world", "</s>", "<pad>", "<unk>"])}

    def get_vocab_size(self):
        return 32

    def token_to_id(self, token):
        return self.ids.get(token)

    def encode(self, text, add_special_tokens=False):
        ids = [self.ids.get(word, self.ids["<unk>"]) for word in text.lower().replace(",", "").split()]
        return SimpleNamespace(ids=ids)

    def decode(self, ids):
        words = {index: word for word, index in self.ids.items()}
        return " ".join(words.get(index, "<unk>") for index in ids)


class FakeModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.stream_calls = 0

    def eval(self):
        return self

    def generate(self, input_ids, **options):
        # Deterministically extend the real input tensor; no checkpoint generation occurs.
        return torch.cat([input_ids, torch.tensor([[1]], dtype=torch.long, device=input_ids.device)], dim=1)

    def generate_stream(self, input_ids, max_new_tokens=20, **options):
        if max_new_tokens:
            yield torch.tensor([[1]], dtype=torch.long, device=input_ids.device)

    def generate_stream(self, input_ids, max_new_tokens=1, **options):
        self.stream_calls += 1
        if max_new_tokens > 0:
            yield torch.tensor([[1]], dtype=torch.long, device=input_ids.device)


def install_fake_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint_test.pt"
    checkpoint.write_bytes(b"not-a-real-checkpoint")
    tokenizer = FakeTokenizer()
    model = FakeModel()
    config = SimpleNamespace(vocab_size=32, context_length=128)
    state = {"step": 7, "tokenizer_path": str(tmp_path / "tokenizer.json")}

    monkeypatch.setattr(api, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(api, "TOKENIZER_PATH", tmp_path / "tokenizer.json")
    monkeypatch.setattr(api, "load_checkpoint", lambda _path: (model, state, config))
    monkeypatch.setattr(api, "load_tokenizer", lambda _path: tokenizer)
    monkeypatch.delenv("VEYRA_TOKENIZER_PATH", raising=False)
    api._model_lifecycle.update({
        "model": None,
        "config": None,
        "tokenizer": None,
        "state": None,
        "checkpoint_path": None,
        "loaded_at": None,
        "is_loaded": False,
    })
    (tmp_path / "tokenizer.json").write_text("{}")
    return checkpoint


def test_health_preserved():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_system_preserved():
    r = client.get("/api/system")
    assert r.status_code == 200
    assert "platform" in r.json()


def test_v1_health_and_models_use_checkpoint_identity(tmp_path, monkeypatch):
    checkpoint = install_fake_checkpoint(tmp_path, monkeypatch)

    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json()["checkpoint"] == str(checkpoint.resolve())
    assert health.json()["step"] == 7

    models = client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "checkpoint_test.pt"
    assert models.json()["data"][0]["owned_by"] == "veyra"
    assert models.json()["data"][0]["capability_status"] == "experimental"

    model_status = client.get("/v1/status")
    assert model_status.status_code == 200
    assert model_status.json()["generation_quality_validated"] is False


def test_v1_completion_real_generation_fixture(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)

    r = client.post("/v1/completions", json={
        "model": "checkpoint_test.pt",
        "prompt": "hello",
        "max_tokens": 4,
        "temperature": 0.8,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["choices"][0]["text"] == "world"
    assert data["usage"]["prompt_tokens"] == 1
    assert data["checkpoint_step"] == 7
    assert data["model"] == "checkpoint_test.pt"


def test_v1_chat_completion_fixture(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)

    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 3,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["choices"][0]["message"]["content"] == "world"


def test_v1_completion_streaming_is_bounded_sse(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)

    r = client.post("/v1/completions", json={"prompt": "hello", "stream": True, "max_tokens": 1})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in r.text
    events = [
        json.loads(line.removeprefix("data: "))
        for line in r.text.splitlines()
        if line.startswith("data: {")
    ]
    assert events[0]["choices"][0]["text"] == "world"
    assert len({event["id"] for event in events}) == 1
    model = api._model_lifecycle["model"]
    assert model.stream_calls >= 1


def test_v1_validation_and_missing_model(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)

    invalid = client.post("/v1/completions", json={"prompt": "", "max_tokens": 1})
    assert invalid.status_code == 422

    unknown = client.post("/v1/completions", json={"model": "unknown", "prompt": "hello"})
    assert unknown.status_code == 404


def test_v1_missing_checkpoint_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "CHECKPOINT_DIR", tmp_path)
    api._model_lifecycle["is_loaded"] = False
    r = client.get("/v1/models")
    assert r.status_code == 404
    assert "checkpoint" in r.json()["detail"].lower()


def test_v1_status_reports_loaded_checkpoint(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)
    r = client.get("/v1/status")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ready"
    assert data["model"] == "checkpoint_test.pt"
    assert data["streaming"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("top_k", 0),
        ("top_p", 0),
    ],
)
def test_v1_rejects_model_invalid_sampling(tmp_path, monkeypatch, field, value):
    install_fake_checkpoint(tmp_path, monkeypatch)
    payload = {"prompt": "hello", field: value}
    r = client.post("/v1/completions", json=payload)
    assert r.status_code == 422


def test_v1_stop_sequence_truncates_safely(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)
    r = client.post("/v1/completions", json={
        "prompt": "hello",
        "stop": "world",
        "max_tokens": 1,
    })
    assert r.status_code == 200
    assert r.json()["choices"][0]["text"] == ""
    assert r.json()["choices"][0]["finish_reason"] == "stop"
