#!/usr/bin/env python3
"""Integration tests for the Soren /v1 API surface (WP03).

All inference uses the deterministic in-memory backend from
``services.api.model_service``; no checkpoint, network or random weights are
involved. Model identity always comes from a temporary approved registry.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from ml.registry.registry import ModelRecord, ModelRegistry
from services.api import main as api
from services.api import model_service
from services.api.model_service import (
    DEFAULT_TEST_TOKENS,
    DeterministicTestBackend,
    ModelService,
)

APPROVED_ID = "soren/approved-text"
DEPLOYED_ID = "soren/deployed-text"
PENDING_ID = "soren/pending-text"
LOADED_ONLY_ID = "soren/loaded-only"


@pytest.fixture()
def registry(tmp_path) -> ModelRegistry:
    return ModelRegistry(tmp_path / "models.json", tmp_path / "transitions.jsonl")


@pytest.fixture()
def approved_record(registry) -> ModelRecord:
    return registry.register(ModelRecord(
        model_id=APPROVED_ID,
        name="Soren Approved Text",
        publisher="Veyra Labs",
        url="https://example.invalid/soren/approved",
        revision="a" * 40,
        context_length=32,
        parameter_count=125_000_000,
        license="Apache-2.0",
        license_url="https://example.invalid/soren/approved/LICENSE",
        origin="veyra-native",
        capabilities=["general"],
        sha256="b" * 64,
        tokenizer_sha256="c" * 64,
        status="validated",
    ))


@pytest.fixture()
def deployed_record(registry) -> ModelRecord:
    return registry.register(ModelRecord(
        model_id=DEPLOYED_ID,
        name="Soren Deployed Text",
        publisher="Veyra Labs",
        context_length=16,
        origin="veyra-native",
        status="deployed",
        # Deployment provenance required by the registry deploy guard (WP02).
        artifact_manifest_sha256="d" * 64,
        tokenizer_sha256="c" * 64,
        source_commit="e" * 40,
        training_run_id="run-test-001",
        dataset_manifest_sha256="f" * 64,
        license_evidence="https://example.invalid/soren/license-review",
        evaluation_report="https://example.invalid/soren/eval-report",
    ))


@pytest.fixture()
def pending_record(registry) -> ModelRecord:
    return registry.register(ModelRecord(
        model_id=PENDING_ID,
        name="Soren Pending Text",
        context_length=32,
        status="under_review",
    ))


@pytest.fixture()
def loaded_only_record(registry) -> ModelRecord:
    return registry.register(ModelRecord(
        model_id=LOADED_ONLY_ID,
        name="Soren Loaded But Not Validated",
        context_length=32,
        status="loaded",
    ))


@pytest.fixture()
def service(registry) -> ModelService:
    return ModelService(registry)


@pytest.fixture()
def client(monkeypatch, service) -> TestClient:
    monkeypatch.setattr(api, "_model_service", service)
    monkeypatch.setattr(api, "_rate_limit_store", {})
    monkeypatch.setattr(api, "API_KEY", None)
    return TestClient(api.app)


def attach_backend(
    service: ModelService,
    record: ModelRecord,
    *,
    tokens=DEFAULT_TEST_TOKENS,
    load: bool = True,
    context_length: int | None = None,
) -> DeterministicTestBackend:
    backend = DeterministicTestBackend.for_record(record, tokens)
    if context_length is not None:
        backend = DeterministicTestBackend(
            replace(backend.metadata, context_length=context_length), tokens
        )
    if load:
        backend.load()
    service.attach_backend(backend)
    return backend


def chat_payload(**overrides):
    payload = {
        "model": APPROVED_ID,
        "messages": [{"role": "user", "content": "hello"}],
    }
    payload.update(overrides)
    return payload


def sse_events(response):
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert lines, "stream contained no SSE data lines"
    assert lines[-1] == "data: [DONE]"
    return [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def test_catalog_contains_only_approved_records(
    client, approved_record, deployed_record, pending_record, loaded_only_record
):
    response = client.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [item["id"] for item in body["data"]] == [APPROVED_ID, DEPLOYED_ID]
    assert {item["capability_status"] for item in body["data"]} <= {"validated", "deployed"}
    assert PENDING_ID not in {item["id"] for item in body["data"]}
    assert LOADED_ONLY_ID not in {item["id"] for item in body["data"]}
    assert body["default_model_id"] == DEPLOYED_ID


def test_model_detail_reports_release_metadata_and_provenance(client, approved_record):
    response = client.get(f"/v1/models/{APPROVED_ID}")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == APPROVED_ID
    assert body["display_name"] == "Soren Approved Text"
    assert body["source"] == "https://example.invalid/soren/approved"
    assert body["revision"] == "a" * 40
    assert body["context_length"] == 32
    assert body["parameter_count"] == 125_000_000
    assert body["license"] == "Apache-2.0"
    assert body["artifact_manifest"] == {"weights": "b" * 64, "tokenizer": "c" * 64}
    assert len(body["artifact_manifest_sha256"]) == 64
    assert body["registry"]["status"] == "validated"
    assert body["registry"]["origin"] == "veyra-native"
    assert body["backend"] == {"loaded": False, "ready": False}


def test_unknown_and_unverified_models_are_404(client, pending_record):
    assert client.get("/v1/models/does/not-exist").status_code == 404
    assert client.get(f"/v1/models/{PENDING_ID}").status_code == 404

    response = client.post(
        "/v1/chat/completions",
        json={"model": PENDING_ID, "messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Readiness / backend gating
# ---------------------------------------------------------------------------


def test_chat_requires_a_loaded_backend(client, service, approved_record):
    payload = chat_payload()

    unavailable = client.post("/v1/chat/completions", json=payload)
    assert unavailable.status_code == 503
    assert APPROVED_ID in unavailable.json()["detail"]

    backend = DeterministicTestBackend.for_record(approved_record)
    service.attach_backend(backend)  # attached but not loaded
    assert client.post("/v1/chat/completions", json=payload).status_code == 503

    backend.load()
    assert client.post("/v1/chat/completions", json=payload).status_code == 200


def test_health_live_and_ready(client, service, approved_record):
    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json() == {"status": "alive", "service": "veyra-api"}

    not_ready = client.get("/health/ready")
    assert not_ready.status_code == 503
    assert not_ready.json()["status"] == "not_ready"
    assert not_ready.json()["catalog_size"] == 1

    attach_backend(service, approved_record)
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["backends"][0]["model_id"] == APPROVED_ID


def test_unverified_model_is_never_served_even_with_a_loaded_backend(
    client, service, pending_record
):
    attach_backend(service, pending_record)

    assert client.get("/v1/models").json()["data"] == []
    assert client.get("/health/ready").status_code == 503
    response = client.post(
        "/v1/chat/completions",
        json={"model": PENDING_ID, "messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Chat completions
# ---------------------------------------------------------------------------


def test_non_stream_chat_reports_content_finish_reason_and_usage(client, service, approved_record):
    attach_backend(service, approved_record, tokens=("alpha", " beta", " gamma"))

    response = client.post("/v1/chat/completions", json=chat_payload(
        max_tokens=2,
        temperature=0.5,
        top_p=0.9,
        top_k=10,
    ))

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == APPROVED_ID
    choice = body["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": "alpha beta"}
    assert choice["finish_reason"] == "length"
    assert set(body["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert body["usage"]["prompt_tokens"] > 0
    assert body["usage"]["completion_tokens"] == 2
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + 2


def test_streaming_chat_emits_sse_chunks_ending_with_done(client, service, approved_record):
    attach_backend(service, approved_record, tokens=("alpha", " beta", " gamma"))

    response = client.post("/v1/chat/completions", json=chat_payload(
        stream=True,
        max_tokens=2,
    ))

    assert response.status_code == 200
    events = sse_events(response)
    assert events
    assert all(event["object"] == "chat.completion.chunk" for event in events)
    assert len({event["id"] for event in events}) == 1
    content = "".join(
        event["choices"][0]["delta"].get("content", "") for event in events
    )
    assert content == "alpha beta"
    final = events[-1]
    assert final["choices"][0]["finish_reason"] == "length"
    assert final["usage"]["completion_tokens"] == 2


def test_stop_sequence_truncates_output(client, service, approved_record):
    attach_backend(service, approved_record, tokens=("one", " two", " three"))

    response = client.post("/v1/chat/completions", json=chat_payload(
        max_tokens=3,
        stop=" two",
    ))

    assert response.status_code == 200
    choice = response.json()["choices"][0]
    assert choice["message"]["content"] == "one"
    assert choice["finish_reason"] == "stop"


def test_chat_uses_default_model_when_model_is_omitted(client, service, deployed_record):
    attach_backend(service, deployed_record)

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )

    assert response.status_code == 200
    assert response.json()["model"] == DEPLOYED_ID


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_context_overflow_is_rejected_before_generation(client, service, approved_record):
    probe = DeterministicTestBackend.for_record(approved_record)
    prompt = api.format_chat_prompt([api.ChatMessage(role="user", content="hello")])
    prompt_tokens = probe.count_tokens(prompt)
    assert prompt_tokens >= 1
    attach_backend(service, approved_record, context_length=prompt_tokens + 1)

    fits = client.post("/v1/chat/completions", json=chat_payload(max_tokens=1))
    assert fits.status_code == 200

    overflows = client.post("/v1/chat/completions", json=chat_payload(max_tokens=2))
    assert overflows.status_code == 422
    assert "context" in overflows.json()["detail"].lower()

    streamed_overflow = client.post(
        "/v1/chat/completions", json=chat_payload(max_tokens=2, stream=True)
    )
    assert streamed_overflow.status_code == 422


@pytest.mark.parametrize(
    "overrides",
    [
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"top_p": 0.0},
        {"top_p": 1.1},
        {"top_k": 0},
        {"max_tokens": 0},
        {"max_tokens": model_service.MAX_OUTPUT_TOKENS + 1},
        {"stop": ["x" * (model_service.MAX_STOP_LENGTH + 1)]},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"messages": []},
    ],
)
def test_invalid_sampling_parameters_are_rejected(client, service, approved_record, overrides):
    attach_backend(service, approved_record)

    response = client.post("/v1/chat/completions", json=chat_payload(**overrides))

    assert response.status_code == 422


def test_model_without_declared_context_is_rejected(client, service, approved_record):
    attach_backend(service, approved_record, context_length=0)

    response = client.post("/v1/chat/completions", json=chat_payload(max_tokens=1))

    assert response.status_code == 422
    assert "context length" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Auth (same API-key dependency used by the API surface)
# ---------------------------------------------------------------------------


def test_api_key_is_enforced_on_v1_routes(client, monkeypatch, approved_record):
    monkeypatch.setattr(api, "API_KEY", "test-secret")

    assert client.get("/v1/models").status_code == 401
    assert client.get(
        "/v1/models", headers={"Authorization": "Bearer wrong"}
    ).status_code == 401
    assert client.get(
        "/v1/models", headers={"Authorization": "Bearer test-secret"}
    ).status_code == 200
    # Health probes stay unauthenticated for load balancers.
    assert client.get("/health/live").status_code == 200
