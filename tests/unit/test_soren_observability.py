#!/usr/bin/env python3
"""Unit tests for the in-process observability registry (WP40).

No network, no GPU, no checkpoints on disk except small tmp fixtures built
with ``checkpoint_hub`` itself. Unknown values must stay ``None``.
"""
from __future__ import annotations

import json
import threading

import pytest

from ml.observability import MetricsRegistry, status_class, training_job_metrics
from ml.training.checkpoint_hub import compute_manifest, write_completed_marker


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def registry() -> MetricsRegistry:
    return MetricsRegistry(clock=FakeClock(), wall_clock=lambda: 123.0, memory_provider=lambda: None)


def record(reg: MetricsRegistry, **overrides) -> None:
    values = dict(route="/v1/chat/completions", model_id="soren/a", status_code=200, latency_seconds=0.01)
    values.update(overrides)
    reg.record_request(**values)


# ---------------------------------------------------------------------------
# Counters / histograms / tokens / errors
# ---------------------------------------------------------------------------


def test_record_request_aggregates_by_route_model_and_status(registry):
    record(registry)
    record(registry, latency_seconds=0.03)
    record(registry, model_id="soren/b", status_code=404, latency_seconds=0.005)
    record(registry, route="/v1/models", model_id=None, status_code=200, latency_seconds=0.0)

    snap = registry.snapshot()
    requests = snap["requests"]
    assert requests["total"] == 4
    assert requests["by_status_class"] == {"2xx": 3, "4xx": 1}
    by_key = {
        (entry["route"], entry["model_id"], entry["status_class"]): entry["count"]
        for entry in requests["by_route_model_status"]
    }
    assert by_key[("/v1/chat/completions", "soren/a", "2xx")] == 2
    assert by_key[("/v1/chat/completions", "soren/b", "4xx")] == 1
    assert by_key[("/v1/models", None, "2xx")] == 1
    assert requests["errors"] == 1
    assert requests["error_rate"] == pytest.approx(0.25)

    latency = snap["latency_seconds"]
    assert latency["count"] == 4
    assert latency["min"] == 0.0
    assert latency["max"] == pytest.approx(0.03)
    assert latency["mean"] == pytest.approx((0.01 + 0.03 + 0.005 + 0.0) / 4)
    assert sum(latency["buckets"].values()) == 4


def test_latency_must_be_finite_and_non_negative(registry):
    record(registry, latency_seconds=0.0)  # zero latency is legal
    with pytest.raises(ValueError):
        record(registry, latency_seconds=-0.001)
    with pytest.raises(ValueError):
        record(registry, latency_seconds=float("inf"))
    with pytest.raises(ValueError):
        record(registry, status_code=99)
    with pytest.raises(ValueError):
        record(registry, prompt_tokens=-1)
    assert registry.snapshot()["requests"]["total"] == 1


def test_tokens_recorded_only_when_known(registry):
    record(registry, prompt_tokens=5, completion_tokens=2)
    record(registry)  # usage unknown: contributes nothing, never guessed
    record(registry, prompt_tokens=3)  # partial: counts prompt only, not in total
    record(registry, total_tokens=10)

    tokens = registry.snapshot()["tokens"]
    assert tokens["prompt_tokens"] == 8
    assert tokens["completion_tokens"] == 2
    # 5+2 derived for first request, +10 explicit; partial request adds no total.
    assert tokens["total_tokens"] == 17
    assert tokens["requests_with_token_usage"] == 3


def test_error_rate_and_throughput_are_null_without_measurements():
    clock = FakeClock(start=50.0)
    reg = MetricsRegistry(clock=clock, wall_clock=lambda: 0.0, memory_provider=lambda: None)
    snap = reg.snapshot()
    assert snap["requests"]["errors"] == 0
    assert snap["requests"]["error_rate"] is None  # 0/0 is undefined, not 0.0
    assert snap["latency_seconds"]["mean"] is None
    assert snap["latency_seconds"]["min"] is None

    clock.now = 52.0
    record(reg)
    snap = reg.snapshot()
    assert snap["uptime_seconds"] == pytest.approx(2.0)
    assert snap["requests"]["throughput_requests_per_second"] == pytest.approx(0.5)
    assert snap["requests"]["error_rate"] == 0.0


def test_concurrency_and_stream_counters_never_go_negative(registry):
    registry.end_request()
    registry.stream_finished(error=True)
    registry.begin_request()
    registry.begin_request()
    registry.stream_started()
    snap = registry.snapshot()
    assert snap["concurrency"] == {"active_requests": 2, "active_streams": 1, "queue_depth": None}
    assert snap["streams"] == {"active": 1, "total_started": 1, "total_finished": 1, "errors": 1}

    registry.end_request()
    registry.end_request()
    registry.end_request()
    registry.stream_finished()
    snap = registry.snapshot()
    assert snap["concurrency"]["active_requests"] == 0
    assert snap["streams"]["active"] == 0
    assert snap["streams"]["total_finished"] == 2


def test_snapshot_is_a_detached_copy(registry):
    record(registry)
    snap = registry.snapshot()
    snap["requests"]["total"] = 999
    snap["tokens"]["prompt_tokens"] = 999
    record(registry, status_code=500)

    fresh = registry.snapshot()
    assert fresh["requests"]["total"] == 2
    assert fresh["tokens"]["prompt_tokens"] == 0
    assert snap["requests"]["total"] == 999  # old snapshot untouched by later records


def test_thread_safe_under_concurrent_recording(registry):
    def worker():
        for _ in range(250):
            record(registry, latency_seconds=0.001, completion_tokens=1)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    snap = registry.snapshot()
    assert snap["requests"]["total"] == 2000
    assert snap["tokens"]["completion_tokens"] == 2000
    assert snap["latency_seconds"]["count"] == 2000


def test_reset_clears_counters(registry):
    record(registry, prompt_tokens=1, completion_tokens=1)
    registry.reset()
    snap = registry.snapshot()
    assert snap["requests"]["total"] == 0
    assert snap["tokens"]["total_tokens"] == 0


def test_status_class_labels():
    assert status_class(200) == "2xx"
    assert status_class(404) == "4xx"
    assert status_class(503) == "5xx"
    assert status_class(99) == "unknown"


def test_unknown_gpu_and_queue_are_null_not_fabricated(registry):
    snap = registry.snapshot()
    assert snap["gpu"] == {"utilization_percent": None, "memory_bytes": None, "source": None}
    assert snap["concurrency"]["queue_depth"] is None
    assert any("never estimated" in note for note in snap["notes"])


def test_memory_null_without_provider_and_value_with_provider():
    assert MetricsRegistry(memory_provider=lambda: None).snapshot()["process_memory"] == {
        "rss_bytes": None,
        "source": None,
    }
    assert MetricsRegistry(memory_provider=lambda: 4096).snapshot()["process_memory"] == {
        "rss_bytes": 4096,
        "source": "custom_provider",
    }

    def boom():
        raise RuntimeError("no psutil")

    assert MetricsRegistry(memory_provider=boom).snapshot()["process_memory"]["rss_bytes"] is None


# ---------------------------------------------------------------------------
# Training-job metrics derivation
# ---------------------------------------------------------------------------


def remote_record(**overrides):
    record_data = {
        "job_id": "job-remote-1",
        "provider": "huggingface_jobs",
        "hardware": {"flavor": "a100-large", "gpu_count": 1, "region": ""},
        "image": "ghcr.io/example/veyra@sha256:" + "a" * 64,
        "source_commit": "b" * 40,
        "config_sha256": "c" * 64,
        "dataset_manifest_sha256": "d" * 64,
        "checkpoint_prefix": "hf://buckets/ns/bucket/runs/job-remote-1",
        "budget": {"currency": "USD", "approved_cap": 100.0, "estimated": 12.5, "actual": 2.5},
        "resume_from": None,
        "status": "running",
        "created_utc": "2026-01-01T00:00:00Z",
        # Recorded progress fields (present only when a launcher writes them).
        "step": 41,
        "tokens_seen": 123456,
        "loss": 0.75,
        "grad_norm": 0.9,
        "learning_rate": 0.0003,
        "tokens_per_second": 800.0,
    }
    record_data.update(overrides)
    return record_data


def test_training_job_metrics_from_remote_record():
    metrics = training_job_metrics(remote_record())

    assert metrics["job_id"] == "job-remote-1"
    assert metrics["status"] == "running"
    assert metrics["step"] == 41
    assert metrics["tokens_seen"] == 123456
    assert metrics["loss"] == pytest.approx(0.75)
    assert metrics["grad_norm"] == pytest.approx(0.9)
    assert metrics["learning_rate"] == pytest.approx(0.0003)
    assert metrics["tokens_per_second"] == pytest.approx(800.0)
    assert metrics["eta_seconds"] is None  # not recorded -> null, not extrapolated
    assert metrics["budget"] == {
        "currency": "USD",
        "approved_cap": 100.0,
        "estimated": 12.5,
        "actual": 2.5,
        "remaining": 97.5,
    }
    assert metrics["checkpoint"]["verified"] is None
    assert metrics["checkpoint"]["status"] == "unknown"
    assert metrics["checkpoint"]["upload_status"] is None
    assert metrics["gpu"]["utilization_percent"] is None
    assert metrics["gpu"]["memory_bytes"] is None


def test_training_job_metrics_local_record_unknowns_stay_null():
    local = {
        "id": "local-job",
        "tenant_id": "local",
        "status": "completed",
        "steps": 2,
        "batch_size": 1,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    metrics = training_job_metrics(local)

    assert metrics["job_id"] == "local-job"
    assert metrics["planned_steps"] == 2
    # "steps" is the planned total; the current step was never recorded.
    assert metrics["step"] is None
    assert metrics["tokens_seen"] is None
    assert metrics["loss"] is None
    assert metrics["grad_norm"] is None
    assert metrics["learning_rate"] is None
    assert metrics["tokens_per_second"] is None
    assert metrics["budget"] == {
        "currency": None,
        "approved_cap": None,
        "estimated": None,
        "actual": None,
        "remaining": None,
    }
    assert any("not recorded" in note for note in metrics["notes"])


def make_checkpoint_dir(tmp_path, *, metrics_payload=None, tamper_after=False):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "weights.bin").write_bytes(b"weights")
    if metrics_payload is not None:
        (ckpt / "metrics.json").write_text(json.dumps(metrics_payload), encoding="utf-8")
    manifest = compute_manifest(ckpt)
    write_completed_marker(ckpt, manifest)
    if tamper_after:
        (ckpt / "weights.bin").write_bytes(b"tampered!")
    return ckpt


def test_training_job_metrics_from_verified_checkpoint_dir(tmp_path):
    ckpt = make_checkpoint_dir(
        tmp_path,
        metrics_payload={
            "step": 9,
            "tokens_seen": 999,
            "loss": 0.25,
            "grad_norm": 1.5,
            "learning_rate": 0.001,
            "tokens_per_second": 42.5,
            "eta_seconds": 99.0,
            "api_key": "checkpoint-secret-value",
        },
    )
    marker = json.loads((ckpt / "COMPLETED").read_text(encoding="utf-8"))
    metrics = training_job_metrics({"id": "job-x", "steps": 100}, checkpoint_dir=ckpt, checkpoint_explicit=True)

    assert metrics["step"] == 9
    assert metrics["tokens_seen"] == 999
    assert metrics["planned_steps"] == 100
    assert metrics["loss"] == pytest.approx(0.25)
    assert metrics["grad_norm"] == pytest.approx(1.5)
    assert metrics["eta_seconds"] == pytest.approx(99.0)
    assert metrics["checkpoint"]["verified"] is True
    assert metrics["checkpoint"]["status"] == "verified"
    assert metrics["checkpoint"]["manifest_sha256"] == marker["manifest_sha256"]
    assert metrics["checkpoint"]["file_count"] == marker["file_count"]
    assert metrics["checkpoint"]["total_bytes"] == marker["total_bytes"]
    assert metrics["checkpoint"]["upload_status"] is None
    assert "checkpoint-secret-value" not in json.dumps(metrics)


def test_training_job_metrics_tampered_checkpoint_is_not_verified(tmp_path):
    ckpt = make_checkpoint_dir(tmp_path, tamper_after=True)
    metrics = training_job_metrics({"id": "job-x"}, checkpoint_dir=ckpt, checkpoint_explicit=True)

    assert metrics["checkpoint"]["verified"] is False
    assert metrics["checkpoint"]["status"] == "verification_failed"
    assert metrics["checkpoint"]["problems"]


def test_training_job_metrics_missing_checkpoint_dir_is_unavailable(tmp_path):
    metrics = training_job_metrics({"id": "job-x"}, checkpoint_dir=tmp_path / "missing", checkpoint_explicit=True)

    assert metrics["checkpoint"]["provided"] is True
    assert metrics["checkpoint"]["verified"] is None
    assert metrics["checkpoint"]["status"] == "unavailable"


def test_training_job_metrics_never_leaks_job_secrets():
    job = remote_record(token="hf_secret_token_value_123456", hf_token="hf_secret_token_value_123456")
    job["budget"] = {**job["budget"], "api_key": "budget-secret-value"}
    metrics = training_job_metrics(job)
    dumped = json.dumps(metrics)

    assert "hf_secret_token_value_123456" not in dumped
    assert "budget-secret-value" not in dumped


def test_training_job_metrics_accepts_record_objects_with_to_dict():
    class RecordLike:
        def to_dict(self):
            return remote_record(job_id="job-obj")

    metrics = training_job_metrics(RecordLike())
    assert metrics["job_id"] == "job-obj"
    assert metrics["budget"]["remaining"] == pytest.approx(97.5)
