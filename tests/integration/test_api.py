#!/usr/bin/env python3
"""Integration tests for FastAPI backend — auth, rate limiting, singleton lifecycle, SSE streaming & telemetry."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from ml.retrieval import RetrievedChunk

import pytest
import torch
from fastapi.testclient import TestClient
from services.api import training_jobs
from services.api.evaluation_runs import EvaluationRunStore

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


def test_production_configuration_rejects_weak_credentials_and_wildcards(monkeypatch):
    monkeypatch.setattr(api, "RUNTIME_ENVIRONMENT", "production")
    monkeypatch.setattr(api, "API_KEY", "short")
    monkeypatch.setattr(api, "CORS_ALLOW_ORIGINS", ["*"])
    monkeypatch.setattr(api, "TRUSTED_HOSTS", ["*"])

    with pytest.raises(RuntimeError, match="Invalid production configuration"):
        api.validate_runtime_configuration()

    monkeypatch.setattr(api, "API_KEY", "a" * 40)
    monkeypatch.setattr(api, "CORS_ALLOW_ORIGINS", ["https://studio.example"])
    monkeypatch.setattr(api, "TRUSTED_HOSTS", ["api.example"])
    api.validate_runtime_configuration()


def test_api_enforces_principal_role_on_protected_routes(monkeypatch):
    token = "reader-test-credential"
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.setenv(
        "VEYRA_API_PRINCIPALS",
        json.dumps({
            fingerprint: {"tenant_id": "test-tenant", "roles": ["reader"]}
        }),
    )

    response = client.post(
        "/api/training/runs",
        json={"steps": 1, "batch_size": 1},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Permission denied"


def test_training_job_routes_hide_records_from_other_tenants(tmp_path, monkeypatch):
    token = "tenant-reader-credential"
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.setenv(
        "VEYRA_API_PRINCIPALS",
        json.dumps({
            fingerprint: {"tenant_id": "tenant-beta", "roles": ["reader"]}
        }),
    )
    store = training_jobs.TrainingJobManager(tmp_path, tmp_path / "jobs.sqlite3")
    with store._session() as connection:
        connection.execute(
            """
            INSERT INTO training_jobs
                (id, tenant_id, status, steps, batch_size, created_at)
            VALUES ('alpha-job', 'tenant-alpha', 'completed', 1, 1, 'created')
            """
        )
    monkeypatch.setattr(api, "_training_jobs", store)
    evaluation_store = EvaluationRunStore(tmp_path, tmp_path / "evaluations.sqlite3")
    evaluation_store.save({"checkpoint": "alpha"}, tenant_id="tenant-alpha")
    monkeypatch.setattr(api, "_evaluation_runs", evaluation_store)
    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/api/training/runs", headers=headers).json() == {"runs": []}
    assert client.get("/api/training/alpha-job", headers=headers).status_code == 404
    assert client.get("/api/evaluations", headers=headers).json() == {"results": []}


def test_checkpoint_tokenizer_requires_identity_and_checks_fingerprint(tmp_path, monkeypatch):
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("fixture tokenizer", encoding="utf-8")
    tokenizer = FakeTokenizer()
    config = SimpleNamespace(vocab_size=32)
    monkeypatch.delenv("VEYRA_TOKENIZER_PATH", raising=False)
    monkeypatch.setattr(api, "load_tokenizer", lambda _path: tokenizer)

    with pytest.raises(api.HTTPException) as missing_identity:
        api._load_checkpoint_tokenizer({}, config)
    assert missing_identity.value.status_code == 409

    with pytest.raises(api.HTTPException) as mismatch:
        api._load_checkpoint_tokenizer(
            {
                "tokenizer_path": str(tokenizer_path),
                "tokenizer_sha256": "0" * 64,
            },
            config,
        )
    assert mismatch.value.status_code == 409

    fingerprint = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    _, compatibility = api._load_checkpoint_tokenizer(
        {"tokenizer_path": str(tokenizer_path), "tokenizer_sha256": fingerprint},
        config,
    )
    assert compatibility == "sha256_verified"


def test_system_preserved():
    r = client.get("/api/system")
    assert r.status_code == 200
    data = r.json()
    assert "platform" in data
    assert "hardware" in data

def test_evaluation_endpoint_persists_results(tmp_path, monkeypatch):
    from ml.evaluation import evaluate as evaluation

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    old_checkpoint = checkpoint_dir / "checkpoint_step_10.pt"
    latest_checkpoint = checkpoint_dir / "checkpoint_final.pt"
    old_checkpoint.write_bytes(b"old fixture")
    latest_checkpoint.write_bytes(b"latest fixture")
    os.utime(old_checkpoint, ns=(1_000_000_000, 1_000_000_000))
    os.utime(latest_checkpoint, ns=(2_000_000_000, 2_000_000_000))
    store = EvaluationRunStore(tmp_path, tmp_path / "state.sqlite3")
    monkeypatch.setattr(api, "_evaluation_runs", store)
    monkeypatch.setattr(api, "CHECKPOINT_DIR", checkpoint_dir)

    def fake_evaluation(checkpoint_path, tokenizer_path, dataset_path):
        assert tokenizer_path == api.TOKENIZER_PATH
        assert dataset_path == api.DATA_PATH
        return {"checkpoint": checkpoint_path.name, "avg_loss": 1.25}

    monkeypatch.setattr(
        evaluation,
        "evaluate_checkpoint",
        fake_evaluation,
    )

    assert client.get("/api/evaluations").json() == {"results": []}
    evaluated = client.post("/api/evaluate")
    history = client.get("/api/evaluations")

    assert evaluated.status_code == 200
    result = evaluated.json()
    assert result["checkpoint"] == "checkpoint_final.pt"
    assert result["id"]
    assert result["created_at"]
    assert history.json() == {"results": [result]}


def test_optional_backend_routes_are_registered_and_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VEYRA_OPENAI_COMPATIBLE_URL", raising=False)

    response = client.get("/v1/backends")

    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": []}


def test_authenticated_local_knowledge_routes_are_registered():
    response = client.get("/api/knowledge/documents")

    assert response.status_code == 200
    assert isinstance(response.json()["documents"], list)


def test_legacy_generation_can_include_reviewed_retrieval_with_attribution(
    tmp_path,
    monkeypatch,
):
    install_fake_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(
        api,
        "search_approved_documents",
        lambda _query, limit, tenant_id="local": [
            RetrievedChunk(
                source_id="guide-1",
                title="Tokenizer guide",
                source_uri="docs/tokenizer.md",
                license="CC-BY-4.0",
                source_version="v1",
                content_sha256="a" * 64,
                chunk_index=0,
                text="world",
                score=-1.0,
            )
        ],
    )

    response = client.post(
        "/api/generate",
        json={"prompt": "hello", "max_new_tokens": 1, "use_retrieval": True},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["retrieval"]["requested"] is True
    assert result["retrieval"]["used"] is True
    assert result["retrieval"]["verification_status"] == "retrieved_unverified"
    assert result["retrieval"]["sources"][0]["source_id"] == "guide-1"
    assert result["context"]["retrieval_used"] is True


def test_legacy_generation_retrieval_rejects_context_overflow(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(
        api,
        "search_approved_documents",
        lambda _query, limit, tenant_id="local": [
            RetrievedChunk(
                source_id="guide-1",
                title="Tokenizer guide",
                source_uri="docs/tokenizer.md",
                license="CC-BY-4.0",
                source_version="v1",
                content_sha256="a" * 64,
                chunk_index=0,
                text=" ".join(["world"] * 400),
                score=-1.0,
            )
        ],
    )

    response = client.post(
        "/api/generate",
        json={
            "prompt": "hello " + "world " * 30,
            "max_new_tokens": 100,
            "use_retrieval": True,
        },
    )

    assert response.status_code == 422


def test_generation_errors_do_not_expose_internal_exception_details(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)
    model, _, _ = api.get_model()

    def fail_with_sensitive_detail(*args, **kwargs):
        raise RuntimeError("C:/private/checkpoint-secret.pt")

    monkeypatch.setattr(model, "generate", fail_with_sensitive_detail)

    response = client.post("/api/generate", json={"prompt": "hello"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Generation failed"
    assert "private" not in response.text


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
    assert data["context"] == {
        "configured_limit": 128,
        "input_tokens": 1,
        "retained_input_tokens": 1,
        "truncated": False,
        "retrieval_used": False,
        "memory_compression_used": False,
        "max_output_tokens": 4,
        "remaining_context_tokens": 123,
    }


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
    api._rate_limit_store.clear()
    monkeypatch.setenv("VEYRA_RATE_LIMIT", "2")
    assert client.get("/api/system", headers={"Authorization": "Bearer test-secret-token-12345"}).status_code == 200
    assert client.get("/api/system", headers={"Authorization": "Bearer test-secret-token-12345"}).status_code == 200
    r_limited = client.get("/api/system", headers={"Authorization": "Bearer test-secret-token-12345"})
    assert r_limited.status_code == 429
    api._rate_limit_store.clear()


def test_v1_completion_counts_eos_in_usage(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)
    model, _, _ = api.get_model()

    def generate_eos(_input_ids, **_options):
        yield torch.tensor([[2]], dtype=torch.long)

    monkeypatch.setattr(model, "generate_stream", generate_eos)
    response = client.post("/v1/completions", json={
        "prompt": "hello",
        "max_tokens": 1,
    })

    assert response.status_code == 200
    data = response.json()
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"] == {
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "total_tokens": 2,
    }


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
    assert data["context"]["input_tokens"] == 3
    assert data["context"]["retained_input_tokens"] == 3
    assert data["context"]["truncated"] is False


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
    assert events[-1]["usage"] == {
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "total_tokens": 2,
    }
    assert events[-1]["context"]["remaining_context_tokens"] == 126
    assert len({event["id"] for event in events}) == 1
    model = api._model_lifecycle["model"]
    assert model.stream_calls >= 1


def test_v1_chat_completion_stream_reports_context_in_final_event(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)

    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "max_tokens": 1,
    })
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]

    assert response.status_code == 200
    assert events[-1]["usage"]["prompt_tokens"] == 3
    assert events[-1]["context"]["retained_input_tokens"] == 3
    assert events[-1]["context"]["remaining_context_tokens"] == 124


def test_v1_validation_and_missing_model(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)

    invalid = client.post("/v1/completions", json={"prompt": "", "max_tokens": 1})
    assert invalid.status_code == 422

    unknown = client.post("/v1/completions", json={"model": "unknown", "prompt": "hello"})
    assert unknown.status_code == 404


def test_v1_completion_context_limit_accepts_boundary_and_rejects_overflow(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)

    at_limit = client.post("/v1/completions", json={
        "prompt": " ".join(["hello"] * 127),
        "max_tokens": 1,
    })
    assert at_limit.status_code == 200
    assert at_limit.json()["context"]["remaining_context_tokens"] == 0

    over_limit = client.post("/v1/completions", json={
        "prompt": " ".join(["hello"] * 128),
        "max_tokens": 1,
    })
    assert over_limit.status_code == 422


def test_legacy_generate_rejects_context_overflow(tmp_path, monkeypatch):
    install_fake_checkpoint(tmp_path, monkeypatch)

    within_limit = client.post("/api/generate", json={
        "prompt": "hello",
        "max_new_tokens": 1,
    })
    assert within_limit.status_code == 200
    assert within_limit.json()["context"]["remaining_context_tokens"] == 126
    assert within_limit.json()["usage"] == {
        "input_tokens": 1,
        "output_tokens": 1,
        "total_tokens": 2,
    }

    response = client.post("/api/generate", json={
        "prompt": " ".join(["hello"] * 128),
        "max_new_tokens": 1,
    })

    assert response.status_code == 422
    assert "context length" in response.json()["detail"]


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


class FakeTrainingProcess:
    def __init__(self):
        self.returncode = None
        self.terminated = False
        self._done = threading.Event()

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired("fake-training", timeout)
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15
        self._done.set()

    def kill(self):
        self.returncode = -9
        self._done.set()


def install_training_job_manager(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    dataset = repo_root / "datasets" / "processed" / "train.pt"
    dataset.parent.mkdir(parents=True)
    dataset.write_bytes(b"fixture")
    manager = training_jobs.TrainingJobManager(repo_root, tmp_path / "state.sqlite3")
    monkeypatch.setattr(api, "_training_jobs", manager)
    monkeypatch.setattr(api, "API_KEY", "training-test-key")
    monkeypatch.setattr(api, "_rate_limit_store", {})
    return manager, repo_root


def test_training_job_create_list_status_logs_cancel_and_persist(tmp_path, monkeypatch):
    manager, repo_root = install_training_job_manager(tmp_path, monkeypatch)
    process = FakeTrainingProcess()
    launched = []

    def fake_popen(argv, **kwargs):
        launched.append((argv, kwargs))
        return process

    monkeypatch.setattr(training_jobs.subprocess, "Popen", fake_popen)
    headers = {"Authorization": "Bearer training-test-key"}
    with TestClient(api.app) as api_client:
        invalid = api_client.post(
            "/api/training/runs",
            json={"steps": 1001, "batch_size": 4},
            headers=headers,
        )
        assert invalid.status_code == 422
        for invalid_payload in (
            {"steps": 0, "batch_size": 4},
            {"steps": 2, "batch_size": 9},
            {"steps": True, "batch_size": 4},
        ):
            response = api_client.post(
                "/api/training/runs",
                json=invalid_payload,
                headers=headers,
            )
            assert response.status_code == 422
        arbitrary_paths = api_client.post(
            "/api/training/runs",
            json={"steps": 2, "batch_size": 2, "output_dir": "outside"},
            headers=headers,
        )
        assert arbitrary_paths.status_code == 422

        created = api_client.post(
            "/api/training/runs",
            json={"steps": 2, "batch_size": 2},
            headers=headers,
        )
        assert created.status_code == 202
        job = created.json()
        assert job["status"] == "running"
        assert job["started_at"] is not None
        assert len(launched) == 1
        conflict = api_client.post(
            "/api/training/runs",
            json={"steps": 1, "batch_size": 1},
            headers=headers,
        )
        assert conflict.status_code == 409
        assert len(launched) == 1
        argv, options = launched[0]
        assert argv[0] == sys.executable
        assert argv[1:3] == ["-m", "ml.training.train_loop"]
        assert argv[argv.index("--data") + 1] == str(repo_root / "datasets" / "processed" / "train.pt")
        output_dir = argv[argv.index("--output-dir") + 1]
        assert str(output_dir).startswith(str(repo_root / "runs" / "training_jobs"))
        assert options["shell"] is False
        assert options["cwd"] == repo_root
        assert "VEYRA_API_KEY" not in options["env"]

        listing = api_client.get("/api/training/runs", headers=headers)
        assert [item["id"] for item in listing.json()["runs"]] == [job["id"]]
        status_response = api_client.get(f"/api/training/{job['id']}", headers=headers)
        assert status_response.json()["status"] == "running"

        log_file = repo_root / "runs" / "training_jobs" / job["id"] / "training.log"
        log_file.write_text("training output\n", encoding="utf-8", newline="\n")
        logs = api_client.get(f"/api/training/{job['id']}/logs", headers=headers)
        assert logs.json() == {
            "run_id": job["id"],
            "logs": "training output\n",
            "truncated": False,
        }
        log_file.write_bytes(b"x" * (training_jobs.MAX_LOG_BYTES + 1))
        bounded_logs = api_client.get(f"/api/training/{job['id']}/logs", headers=headers).json()
        assert bounded_logs["truncated"] is True
        assert len(bounded_logs["logs"]) == training_jobs.MAX_LOG_BYTES

        cancelled = api_client.post(f"/api/training/{job['id']}/cancel", headers=headers)
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert process.terminated is True

    reopened = training_jobs.TrainingJobManager(repo_root, manager.db_path)
    assert reopened.get(job["id"])["status"] == "cancelled"


def test_training_job_recovery_marks_stale_without_signalling_process(tmp_path, monkeypatch):
    manager, repo_root = install_training_job_manager(tmp_path, monkeypatch)
    process = FakeTrainingProcess()
    monkeypatch.setattr(training_jobs.subprocess, "Popen", lambda *_args, **_kwargs: process)

    job = manager.create(steps=1, batch_size=1)
    restarted_manager = training_jobs.TrainingJobManager(repo_root, manager.db_path)
    restarted_manager.reconcile_stale_jobs()

    assert restarted_manager.get(job["id"])["status"] == "interrupted"
    assert process.terminated is False
    process.terminate()
