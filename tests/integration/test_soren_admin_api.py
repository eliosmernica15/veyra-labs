#!/usr/bin/env python3
"""Integration tests for the protected admin/deployment API (WP21).

No network and no real checkpoints: the registry lives in ``tmp_path`` and the
training-job store is a temporary SQLite database. Hash verification uses the
same canonical manifest digest as ``ml/serving/backends.py``.
"""
from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from ml.registry.registry import ModelRecord, ModelRegistry
from ml.serving.backends import manifest_sha256
from services.api import main as api
from services.api import training_jobs
from services.api.model_service import ModelService

ADMIN_KEY = "admin-test-secret"
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN_KEY}"}

WEIGHTS = "b" * 64
TOKENIZER = "c" * 64
MANIFEST = {"weights": WEIGHTS, "tokenizer": TOKENIZER}
MANIFEST_SHA = manifest_sha256(MANIFEST)


@pytest.fixture()
def registry(tmp_path) -> ModelRegistry:
    return ModelRegistry(tmp_path / "models.json", tmp_path / "transitions.jsonl")


@pytest.fixture()
def service(registry) -> ModelService:
    return ModelService(registry)


@pytest.fixture()
def client(monkeypatch, service) -> TestClient:
    monkeypatch.setattr(api, "_model_service", service)
    monkeypatch.setattr(api, "_rate_limit_store", {})
    monkeypatch.setattr(api, "API_KEY", ADMIN_KEY)
    monkeypatch.delenv("VEYRA_API_PRINCIPALS", raising=False)
    return TestClient(api.app)


def release_record(model_id: str, *, status: str = "validated", **overrides) -> ModelRecord:
    """A registry record whose pinned hashes re-derive to its manifest digest."""
    values = dict(
        model_id=model_id,
        name=f"Soren {model_id}",
        publisher="Veyra Labs",
        origin="veyra-native",
        context_length=32,
        revision="a" * 40,
        license="Apache-2.0",
        license_url="https://example.invalid/soren/LICENSE",
        sha256=WEIGHTS,
        tokenizer_sha256=TOKENIZER,
        artifact_manifest_sha256=MANIFEST_SHA,
        status=status,
    )
    if status == "deployed":
        values.update(
            source_commit="e" * 40,
            training_run_id="run-test-001",
            dataset_manifest_sha256="f" * 64,
            license_evidence="https://example.invalid/soren/license-review",
            evaluation_report="https://example.invalid/soren/eval-report",
        )
    values.update(overrides)
    return ModelRecord(**values)


# ---------------------------------------------------------------------------
# Authentication / authorization
# ---------------------------------------------------------------------------


def test_admin_routes_require_a_bearer_key(client):
    for method, path in (
        ("get", "/admin/training/jobs"),
        ("post", "/admin/models/soren/any/activate"),
    ):
        assert getattr(client, method)(path).status_code == 401, path
        assert getattr(client, method)(
            path, headers={"Authorization": "Bearer wrong"}
        ).status_code == 401, path


def test_admin_routes_fail_closed_without_any_credential_system(client, monkeypatch):
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.delenv("VEYRA_API_PRINCIPALS", raising=False)

    response = client.post("/admin/models/soren/any/activate")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert client.get("/admin/training/jobs").status_code == 401


def test_reader_principal_cannot_use_admin_routes(client, monkeypatch):
    token = "reader-principal-token"
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.setenv(
        "VEYRA_API_PRINCIPALS",
        json.dumps({fingerprint: {"tenant_id": "tenant-alpha", "roles": ["reader"]}}),
    )
    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/admin/training/jobs", headers=headers).status_code == 403
    assert client.post(
        "/admin/models/soren/any/activate", headers=headers
    ).status_code == 403


def test_unauthenticated_activation_never_changes_the_alias(client, registry):
    record = registry.register(release_record("soren/guarded"))

    assert client.post(f"/admin/models/{record.model_id}/activate").status_code == 401
    assert registry.aliases.get("default_release") is None


# ---------------------------------------------------------------------------
# Model activation
# ---------------------------------------------------------------------------


def test_activate_updates_default_alias_and_returns_provenance(client, registry):
    first = registry.register(release_record("soren/first"))
    second = registry.register(release_record("soren/second"))
    registry.aliases.set("default_release", first.model_id, "pre-existing default")

    response = client.post(
        f"/admin/models/{second.model_id}/activate", headers=ADMIN_HEADERS
    )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "admin.model_activation"
    assert body["model_id"] == second.model_id
    assert body["default_model_id"] == second.model_id
    assert body["previous_default_model_id"] == first.model_id
    assert body["alias"] == "default_release"
    assert body["registry_status"] == "validated"
    provenance = body["provenance"]
    assert provenance["artifact_manifest"] == MANIFEST
    assert provenance["artifact_manifest_sha256"] == MANIFEST_SHA
    assert provenance["tokenizer_sha256"] == TOKENIZER
    assert provenance["license"] == "Apache-2.0"
    assert provenance["revision"] == "a" * 40
    audit = body["audit"]
    assert audit["action"] == "activate"
    assert audit["from"] == first.model_id
    assert audit["to"] == second.model_id
    assert audit["principal_id"] == "legacy-api-key"
    assert audit["request_id"]

    assert registry.aliases.get("default_release") == second.model_id
    catalog = client.get("/v1/models", headers=ADMIN_HEADERS).json()
    assert catalog["default_model_id"] == second.model_id

    # The change is rollback-able to the previous release.
    assert registry.aliases.rollback("default_release") == first.model_id
    assert registry.aliases.get("default_release") == first.model_id
    assert client.get(
        "/v1/models", headers=ADMIN_HEADERS
    ).json()["default_model_id"] == first.model_id

    # Every alias change is audit-logged on disk.
    audit_lines = [
        json.loads(line)
        for line in registry.aliases.audit_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [entry["action"] for entry in audit_lines] == ["set", "set", "rollback"]


def test_activate_deployed_model_is_allowed(client, registry):
    deployed = registry.register(release_record("soren/deployed", status="deployed"))

    response = client.post(
        f"/admin/models/{deployed.model_id}/activate", headers=ADMIN_HEADERS
    )

    assert response.status_code == 200
    assert response.json()["registry_status"] == "deployed"


def test_activate_unknown_model_returns_404(client):
    response = client.post("/admin/models/soren/does-not-exist/activate", headers=ADMIN_HEADERS)

    assert response.status_code == 404
    assert "does-not-exist" in response.json()["detail"]


def test_activate_rejects_unvalidated_or_unlicensed_models(client, registry):
    pending = registry.register(release_record("soren/pending", status="under_review"))
    unlicensed = registry.register(
        release_record("soren/unlicensed", license="", license_url="")
    )

    for record in (pending, unlicensed):
        response = client.post(
            f"/admin/models/{record.model_id}/activate", headers=ADMIN_HEADERS
        )
        assert response.status_code == 409, record.model_id

    assert registry.aliases.get("default_release") is None


def test_activate_rejects_manifest_and_tokenizer_mismatch(client, registry):
    records = (
        registry.register(
            release_record("soren/bad-manifest", artifact_manifest_sha256="d" * 64)
        ),
        registry.register(release_record("soren/no-manifest", artifact_manifest_sha256="")),
        registry.register(release_record("soren/no-tokenizer", tokenizer_sha256="")),
        registry.register(release_record("soren/no-weights", sha256="")),
    )

    for record in records:
        response = client.post(
            f"/admin/models/{record.model_id}/activate", headers=ADMIN_HEADERS
        )
        assert response.status_code == 409, record.model_id

    assert registry.aliases.get("default_release") is None


def test_admin_mutations_are_rate_limited(client, registry, monkeypatch):
    record = registry.register(release_record("soren/rate-limited"))
    monkeypatch.setattr(api, "ADMIN_RATE_LIMIT", 1)

    first = client.post(f"/admin/models/{record.model_id}/activate", headers=ADMIN_HEADERS)
    second = client.post(f"/admin/models/{record.model_id}/activate", headers=ADMIN_HEADERS)

    assert first.status_code == 200
    assert second.status_code == 429


# ---------------------------------------------------------------------------
# Training jobs (read-only)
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
            VALUES ('local-job', 'local', 'completed', 2, 1,
                    '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:01+00:00')
            """
        )
        connection.execute(
            """
            INSERT INTO training_jobs
                (id, tenant_id, status, steps, batch_size, created_at)
            VALUES ('other-tenant-job', 'tenant-other', 'running', 1, 1,
                    '2026-01-02T00:00:00+00:00')
            """
        )
    job_dir = repo_root / "runs" / "training_jobs" / "local-job"
    job_dir.mkdir(parents=True)
    (job_dir / "training.log").write_bytes(b"epoch 1 loss 0.5\n")
    monkeypatch.setattr(api, "_training_jobs", store)
    return store


def test_training_job_list_detail_and_logs(client, job_store):
    listing = client.get("/admin/training/jobs", headers=ADMIN_HEADERS)
    assert listing.status_code == 200
    assert [job["id"] for job in listing.json()["jobs"]] == ["local-job"]

    detail = client.get("/admin/training/jobs/local-job", headers=ADMIN_HEADERS)
    assert detail.status_code == 200
    assert detail.json()["id"] == "local-job"
    assert detail.json()["status"] == "completed"
    assert detail.json()["steps"] == 2

    logs = client.get("/admin/training/jobs/local-job/logs", headers=ADMIN_HEADERS)
    assert logs.status_code == 200
    assert logs.json()["job"]["id"] == "local-job"
    assert logs.json()["logs"] == "epoch 1 loss 0.5\n"
    assert logs.json()["truncated"] is False


def test_training_jobs_are_tenant_scoped_and_read_only(client, job_store):
    assert client.get(
        "/admin/training/jobs/other-tenant-job", headers=ADMIN_HEADERS
    ).status_code == 404
    assert client.get(
        "/admin/training/jobs/other-tenant-job/logs", headers=ADMIN_HEADERS
    ).status_code == 404
    assert client.get(
        "/admin/training/jobs/missing", headers=ADMIN_HEADERS
    ).status_code == 404
    assert client.get(
        "/admin/training/jobs/missing/logs", headers=ADMIN_HEADERS
    ).status_code == 404
    assert client.post("/admin/training/jobs", headers=ADMIN_HEADERS).status_code == 405


# ---------------------------------------------------------------------------
# Existing routes are untouched
# ---------------------------------------------------------------------------


def test_existing_routes_are_unaffected(client, registry):
    registry.register(release_record("soren/legacy-catalog"))

    assert client.get("/api/health").json() == {"status": "ok", "service": "veyra-api"}
    assert client.get("/health/live").status_code == 200
    # Public /v1 keeps the existing auth semantics: key required when
    # configured, but no anonymous bypass is added by the admin surface.
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=ADMIN_HEADERS).status_code == 200
