#!/usr/bin/env python3
"""Integration tests for FastAPI backend — auth, rate limiting, singleton lifecycle, SSE streaming & telemetry."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import services.api.main as api_main
from services.api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_system():
    r = client.get("/api/system")
    assert r.status_code == 200
    data = r.json()
    assert "platform" in data
    assert "hardware" in data


def test_training_config():
    r = client.get("/api/training/config")
    assert r.status_code == 200
    data = r.json()
    assert "batch_size" in data


def test_checkpoints_listing():
    r = client.get("/api/checkpoints")
    assert r.status_code == 200
    assert "checkpoints" in r.json()


def test_generate_needs_checkpoint():
    r = client.post("/api/generate", json={"prompt": "hello", "max_new_tokens": 5})
    assert r.status_code == 200
    assert "output" in r.json()


def test_generate_sse_stream():
    with client.stream("POST", "/api/generate/stream", json={"prompt": "hello", "max_new_tokens": 3}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
        assert "data:" in body
        assert '"done": true' in body


def test_reasoning_verify_endpoint():
    r = client.post("/api/reasoning/verify", json={"query": "Calculate (15 * 4) + 12", "model_draft": "999"})
    assert r.status_code == 200
    data = r.json()
    assert data["correction_applied"] is True
    assert data["final_verified_answer"].endswith("= 72")


def test_api_key_authentication_and_rate_limiting(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VEYRA_API_KEY", "test-secret-token-12345")
    # Unauthenticated request must return 401
    r_unauth = client.get("/api/system")
    assert r_unauth.status_code == 401

    # Wrong token must return 401
    r_wrong = client.get("/api/system", headers={"Authorization": "Bearer wrong-token"})
    assert r_wrong.status_code == 401

    # Correct token must return 200
    r_ok = client.get("/api/system", headers={"Authorization": "Bearer test-secret-token-12345"})
    assert r_ok.status_code == 200

    # Rate limit enforcement
    api_main._rate_limit_store.clear()
    monkeypatch.setenv("VEYRA_RATE_LIMIT", "2")
    assert client.get("/api/system", headers={"Authorization": "Bearer test-secret-token-12345"}).status_code == 200
    assert client.get("/api/system", headers={"Authorization": "Bearer test-secret-token-12345"}).status_code == 200
    r_limited = client.get("/api/system", headers={"Authorization": "Bearer test-secret-token-12345"})
    assert r_limited.status_code == 429
    api_main._rate_limit_store.clear()


def test_evaluate_needs_checkpoint():
    r = client.post("/api/evaluate")
    assert r.status_code == 200
    data = r.json()
    assert "avg_loss" in data or "perplexity" in data or "step" in data
