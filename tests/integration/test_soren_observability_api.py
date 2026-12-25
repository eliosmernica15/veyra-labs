#!/usr/bin/env python3
"""Integration tests for WP40 observability endpoints.

Real TestClient calls against the deterministic in-memory backend; no
network, no real checkpoints. Metrics are scraped through the protected
``GET /v1/metrics`` endpoint (admin semantics), never by reading the
registry directly in assertions about the wire format.
"""
from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from ml.observability import MetricsRegistry
from ml.registry.registry import ModelRecord, ModelRegistry
from ml.training.checkpoint_hub import compute_manifest, write_completed_marker
from services.api import main as api
from services.api import training_jobs
from services.api.model_service import DeterministicTestBackend, ModelService

APPROVED_ID = "soren/approved-text"
ADMIN_KEY = "observability-admin-secret"
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN_KEY}"}
CHECKPOINT_SECRET = "checkpoint-dir-secret-value"


@pytest.fixture()
def registry(tmp_path) -> ModelRegistry:
    return ModelRegistry(tmp_path / "models.json", tmp_path / "transitions.jsonl")


@pytest.fixture()
def service(registry) -> ModelService:
    return ModelService(registry)


@pytest.fixture()
def approved_record(registry) -> ModelRecord:
    return registry.register(ModelRecord(
        model_id=APPROVED_ID,
        name="Soren Approved Text",
        publisher="Veyra Labs",
        context_length=64,
        origin="veyra-native",
        capabilities=["general"],
        sha256="b" * 64,
        tokenizer_sha256="c" * 64,
        license="Apache-2.0",
        status="validated",
    ))


@pytest.fixture()
def metrics() -> MetricsRegistry:
    # Deterministic null memory: psutil is not consulted in these tests.
    return MetricsRegistry(memory_provider=lambda: None)


@pytest.fixture()
def client(monkeypatch, service, metrics) -> TestClient:
    monkeypatch.setattr(api, "_model_service", service)
    monkeypatch.setattr(api, "_metrics", metrics)
    monkeypatch.setattr(api, "_rate_limit_store", {})
    monkeypatch.setattr(api, "API_KEY", ADMIN_KEY)
    monkeypatch.delenv("VEYRA_API_PRINCIPALS", raising=False)
    monkeypatch.delenv("VEYRA_JOB_CHECKPOINT_DIR", raising=False)
    return TestClient(api.app)


def attach_backend(service: ModelService, record: ModelRecord, tokens=("alpha", " beta", " gamma")):
    backend = DeterministicTestBackend.for_record(record, tokens)
    backend.load()
    service.attach_backend(backend)
    return backend


def chat(client: TestClient, **overrides):
    payload = {"model": APPROVED_ID, "messages": [{"role": "user", "content": "hello"}]}
    payload.update(overrides)
    return client.post("/v1/chat/completions", json=payload, headers=ADMIN_HEADERS)


def scrape(client: TestClient):
    response = client.get("/v1/metrics", headers=ADMIN_HEADERS)
    assert response.status_code == 200
    return response.json()


def by_route_model(payload, route, model_id, status_class="2xx"):
    for entry in payload["requests"]["by_route_model_status"]:
        if (
            entry["route"] == route
            and entry["model_id"] == model_id
            and entry["status_class"] == status_class
        ):
            return entry["count"]
    return 0


# ---------------------------------------------------------------------------
# Recording: chat, catalog, streams, errors
# ---------------------------------------------------------------------------


def test_chat_requests_tokens_and_latency_are_recorded(client, service, approved_record):
    attach_backend(service, approved_record)

    response = chat(client, max_tokens=2)
    assert response.status_code == 200
    usage = response.json()["usage"]

    payload = scrape(client)
    assert payload["object"] == "soren.metrics"
    assert payload["requests"]["total"] == 1  # the /v1/metrics scrape itself is not counted
    assert by_route_model(payload, "/v1/chat/completions", APPROVED_ID) == 1
    assert payload["tokens"]["completion_tokens"] == usage["completion_tokens"] == 2
    assert payload["tokens"]["prompt_tokens"] == usage["prompt_tokens"]
    assert payload["tokens"]["total_tokens"] == usage["total_tokens"]
    latency = payload["latency_seconds"]
    assert latency["count"] == 1
    assert latency["mean"] is not None and latency["mean"] >= 0
    assert latency["max"] is not None and latency["max"] >= 0
    assert payload["concurrency"]["active_requests"] == 0
    assert payload["streams"]["active"] == 0
    assert payload["uptime_seconds"] >= 0


def test_catalog_requests_are_recorded_with_route_template(client, service, approved_record):
    attach_backend(service, approved_record)

    assert client.get("/v1/models", headers=ADMIN_HEADERS).status_code == 200
    assert client.get(f"/v1/models/{APPROVED_ID}", headers=ADMIN_HEADERS).status_code == 200

    payload = scrape(client)
    assert payload["requests"]["total"] == 2
    assert by_route_model(payload, "/v1/models", None) == 1
    assert by_route_model(payload, "/v1/models/{model_id:path}", APPROVED_ID) == 1


def test_streaming_chat_counts_stream_and_tokens(client, service, approved_record):
    attach_backend(service, approved_record)

    response = chat(client, max_tokens=2, stream=True)
    assert response.status_code == 200

    payload = scrape(client)
    assert payload["streams"]["total_started"] == 1
    assert payload["streams"]["total_finished"] == 1
    assert payload["streams"]["active"] == 0
    assert payload["streams"]["errors"] == 0
    assert payload["tokens"]["completion_tokens"] == 2
    assert by_route_model(payload, "/v1/chat/completions", APPROVED_ID) == 1


def test_errors_are_counted_with_model_attribution(client, service, approved_record):
    attach_backend(service, approved_record)

    missing = client.post(
        "/v1/chat/completions",
        json={"model": "soren/does-not-exist", "messages": [{"role": "user", "content": "hello"}]},
        headers=ADMIN_HEADERS,
    )
    assert missing.status_code == 404
    assert client.get("/v1/models/soren/nope", headers=ADMIN_HEADERS).status_code == 404

    payload = scrape(client)
    assert payload["requests"]["errors"] == 2
    assert payload["requests"]["by_status_class"]["4xx"] == 2
    assert payload["error_rate"] == 1.0
    assert by_route_model(payload, "/v1/chat/completions", "soren/does-not-exist", "4xx") == 1
    # Error latency is recorded too, and always >= 0.
    assert payload["latency_seconds"]["count"] == 2
    assert payload["tokens"]["requests_with_token_usage"] == 0


def test_unknown_gpu_memory_and_training_fields_are_null(client, service, approved_record):
    attach_backend(service, approved_record)
    chat(client, max_tokens=1)

    payload = scrape(client)
    assert payload["gpu"] == {"utilization_percent": None, "memory_bytes": None, "source": None}
    assert payload["concurrency"]["queue_depth"] is None
    assert payload["training"]["loss"] is None
    assert payload["training"]["grad_norm"] is None
    assert payload["training"]["learning_rate"] is None
    assert payload["training"]["tokens_per_second"] is None
    assert payload["training"]["current_step"] is None
    assert payload["training"]["eta_seconds"] is None
    assert payload["fallback_route"] is None
    # Deterministic test backend reports no memory; null, not invented.
    assert payload["process_memory"] == {"rss_bytes": None, "source": None}
    assert len(payload["models"]) == 1
    model = payload["models"][0]
    assert model["model_id"] == APPROVED_ID
    assert model["load_status"] == "loaded"
    assert model["ready"] is True
    assert model["memory_bytes"] is None
    assert model["provenance"]["registry_status"] == "validated"
    assert any("never estimated" in note for note in payload["notes"])


def test_unloaded_model_reports_not_loaded(client, service, approved_record):
    payload = scrape(client)
    assert payload["models"][0]["load_status"] == "not_loaded"
    assert payload["models"][0]["ready"] is False


# ---------------------------------------------------------------------------
# Auth: /v1/metrics must not leak to unauthenticated or non-admin callers
# ---------------------------------------------------------------------------


def test_metrics_requires_admin_key(client, approved_record):
    unauthenticated = client.get("/v1/metrics")
    assert unauthenticated.status_code == 401
    assert "uptime_seconds" not in unauthenticated.text
    assert APPROVED_ID not in unauthenticated.text

    assert client.get("/v1/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert scrape(client)["object"] == "soren.metrics"


def test_metrics_fails_closed_without_any_credential_system(client, monkeypatch):
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.delenv("VEYRA_API_PRINCIPALS", raising=False)

    response = client.get("/v1/metrics")
    assert response.status_code == 401
    assert "uptime_seconds" not in response.text


def test_metrics_rejects_non_admin_principal(client, monkeypatch):
    reader_token = "reader-observability-token"
    admin_token = "admin-observability-token"
    principals = {
        hashlib.sha256(reader_token.encode()).hexdigest(): {
            "tenant_id": "local",
            "roles": ["reader"],
        },
        hashlib.sha256(admin_token.encode()).hexdigest(): {
            "tenant_id": "local",
            "roles": ["admin"],
        },
    }
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.setenv("VEYRA_API_PRINCIPALS", json.dumps(principals))

    assert client.get(
        "/v1/metrics", headers={"Authorization": f"Bearer {reader_token}"}
    ).status_code == 403
    assert client.get(
        "/v1/metrics", headers={"Authorization": f"Bearer {admin_token}"}
    ).status_code == 200


# ---------------------------------------------------------------------------
# Per-job training metrics
# ---------------------------------------------------------------------------


@pytest.fixture()
def job_store(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    store = training_jobs.TrainingJobManager(repo_root, tmp_path / "state.sqlite3")
    with store._session() as connection:
        connection.execute(
            """
            INSERT INTO training_jobs
                (id, tenant_id, status, steps, batch_size, created_at, started_at)
            VALUES ('local-obs-job', 'local', 'running', 100, 4,
                    '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:01+00:00')
            """
        )
    monkeypatch.setattr(api, "_training_jobs", store)
    return store


@pytest.fixture()
def checkpoint_dir(tmp_path):
    ckpt = tmp_path / "bucket-checkpoint"
    ckpt.mkdir()
    (ckpt / "weights.bin").write_bytes(b"weights")
    (ckpt / "metrics.json").write_text(
        json.dumps(
            {
                "step": 7,
                "tokens_seen": 999,
                "loss": 0.5,
                "grad_norm": 1.25,
                "learning_rate": 0.001,
                "tokens_per_second": 10.0,
                "api_key": CHECKPOINT_SECRET,
            }
        ),
        encoding="utf-8",
    )
    write_completed_marker(ckpt, compute_manifest(ckpt))
    return ckpt


def test_job_metrics_from_local_record_and_checkpoint(client, job_store, checkpoint_dir):
    response = client.get(
        "/admin/training/jobs/local-obs-job/metrics",
        headers=ADMIN_HEADERS,
        params={"checkpoint_dir": str(checkpoint_dir)},
    )
    assert response.status_code == 200
    body = response.json()

    assert body["object"] == "soren.training_job_metrics"
    assert body["job_id"] == "local-obs-job"
    assert body["status"] == "running"
    assert body["planned_steps"] == 100
    # Current step/tokens come from the checkpoint metrics file, not the
    # planned step count in the local store.
    assert body["step"] == 7
    assert body["tokens_seen"] == 999
    assert body["loss"] == pytest.approx(0.5)
    assert body["grad_norm"] == pytest.approx(1.25)
    assert body["eta_seconds"] is None  # not recorded anywhere -> null
    assert body["checkpoint"]["verified"] is True
    assert body["checkpoint"]["status"] == "verified"
    assert body["checkpoint"]["manifest_sha256"]
    assert body["checkpoint"]["upload_status"] is None
    # The local store records no budget: nulls, never estimates.
    assert body["budget"] == {
        "currency": None,
        "approved_cap": None,
        "estimated": None,
        "actual": None,
        "remaining": None,
    }
    assert body["gpu"] == {"utilization_percent": None, "memory_bytes": None, "source": None}
    assert CHECKPOINT_SECRET not in response.text
    assert ADMIN_KEY not in response.text


def test_job_metrics_without_checkpoint_dir_reports_unknown_verification(client, job_store):
    response = client.get("/admin/training/jobs/local-obs-job/metrics", headers=ADMIN_HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["checkpoint"]["provided"] is False
    assert body["checkpoint"]["verified"] is None
    assert body["checkpoint"]["status"] == "unknown"
    assert body["step"] is None
    assert body["tokens_seen"] is None


def test_job_metrics_budget_comes_from_job_record(client, monkeypatch):
    remote_job = {
        "job_id": "remote-1",
        "provider": "huggingface_jobs",
        "status": "running",
        "step": 41,
        "tokens_seen": 123456,
        "budget": {"currency": "USD", "approved_cap": 100.0, "estimated": 12.5, "actual": 2.5},
        "token": "remote-job-secret-value",
    }

    class StubStore:
        def get(self, job_id, *, tenant_id="local"):
            return dict(remote_job) if job_id == "remote-1" else None

    monkeypatch.setattr(api, "_training_jobs", StubStore())

    response = client.get("/admin/training/jobs/remote-1/metrics", headers=ADMIN_HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["step"] == 41
    assert body["tokens_seen"] == 123456
    assert body["budget"]["approved_cap"] == 100.0
    assert body["budget"]["estimated"] == 12.5
    assert body["budget"]["actual"] == 2.5
    assert body["budget"]["remaining"] == pytest.approx(97.5)
    assert "remote-job-secret-value" not in response.text


def test_job_metrics_auth_and_unknown_job(client, job_store, checkpoint_dir):
    url = "/admin/training/jobs/local-obs-job/metrics"
    assert client.get(url, params={"checkpoint_dir": str(checkpoint_dir)}).status_code == 401
    assert client.get(
        url,
        headers={"Authorization": "Bearer wrong"},
        params={"checkpoint_dir": str(checkpoint_dir)},
    ).status_code == 401
    assert client.get(
        "/admin/training/jobs/missing/metrics", headers=ADMIN_HEADERS
    ).status_code == 404


def test_metrics_responses_never_contain_the_api_key(client, service, approved_record):
    attach_backend(service, approved_record)
    chat(client, max_tokens=1)

    assert ADMIN_KEY not in json.dumps(scrape(client))
