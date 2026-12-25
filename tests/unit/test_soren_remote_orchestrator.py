"""Tests for the Soren remote training orchestrator (WP07)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ml.models.veyra007_008 import Veyra007Config
from ml.training.checkpoint_hub import compute_manifest, write_completed_marker
from ml.training.job_launcher import (
    BudgetExceededError,
    BudgetPolicy,
    HFJobsProvider,
    HardwareSpec,
    JobLauncher,
    JobLauncherError,
    JobRecord,
    JobRequest,
    ProviderError,
    RecordValidationError,
    RecordingRunner,
    ResumeNotAllowedError,
    budget_report,
    build_job_inspect_command,
    build_job_run_command,
    load_budget,
    load_job_config,
    parse_inspect_status,
    parse_job_id,
    require_budget,
    validate_image_for_execution,
)
from ml.training.train_loop import train
from scripts import run_soren_pretrain as pretrain

REPO_ROOT = Path(__file__).resolve().parents[2]
DIGEST = "ab" * 32
SOURCE_COMMIT = "1" * 40
IMAGE = f"ghcr.io/acme/veyra-soren-train@sha256:{DIGEST}"
PREFIX = "hf://buckets/acme/soren-training/runs/run-1"
JOB_ID = "0123456789abcdef01234567"

TINY_SOREN_CONFIG = Veyra007Config(
    vocab_size=64,
    context_length=16,
    embed_dim=32,
    num_layers=1,
    num_heads=2,
    num_kv_heads=1,
    intermediate_dim=64,
    mtp_num_heads=0,
)


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


def make_request(**overrides) -> JobRequest:
    values: dict = {
        "command": ("python", "scripts/run_soren_pretrain.py", "--execute"),
        "image": IMAGE,
        "source_commit": SOURCE_COMMIT,
        "config_sha256": "cd" * 32,
        "dataset_manifest_sha256": "ef" * 32,
        "checkpoint_prefix": PREFIX,
        "estimated_cost_usd": 1.0,
        "hardware": HardwareSpec(flavor="a100-large", gpu_count=1, region="us-east-1"),
        "resume_from": None,
        "job_name": "soren-125m-pretrain",
        "timeout": "4h",
    }
    values.update(overrides)
    return JobRequest(**values)


def make_record(**overrides) -> JobRecord:
    values: dict = {
        "job_id": JOB_ID,
        "provider": "huggingface_jobs",
        "hardware": {"flavor": "a100-large", "gpu_count": 1, "region": "us-east-1"},
        "image": IMAGE,
        "source_commit": SOURCE_COMMIT,
        "config_sha256": "cd" * 32,
        "dataset_manifest_sha256": "ef" * 32,
        "checkpoint_prefix": PREFIX,
        "budget": {"currency": "USD", "approved_cap": 10.0, "estimated": 1.0, "actual": 0.0},
        "resume_from": None,
        "status": "submitted",
        "created_utc": "2026-12-23T00:00:00Z",
    }
    values.update(overrides)
    return JobRecord(**values)


def approved_budget(**overrides) -> BudgetPolicy:
    values: dict = {
        "approved_cap_usd": 10.0,
        "per_job_cap_usd": 5.0,
        "currency": "USD",
        "approval_ref": "OWNER-APPROVAL-1",
        "source": "test-budget.yaml",
    }
    values.update(overrides)
    return BudgetPolicy(**values)


def ready_checkpoint(root: Path) -> Path:
    (root / "nested").mkdir(parents=True, exist_ok=True)
    (root / "model.pt").write_bytes(b"weights")
    (root / "nested" / "optimizer.pt").write_bytes(b"optimizer")
    write_completed_marker(root, compute_manifest(root))
    return root


# ---------------------------------------------------------------------------
# Budget guard
# ---------------------------------------------------------------------------


def test_zero_budget_refuses_submission():
    runner = RecordingRunner()
    launcher = JobLauncher(
        HFJobsProvider(runner),
        BudgetPolicy(
            approved_cap_usd=0,
            per_job_cap_usd=0,
            source="configs/remote/soren_budget.yaml",
        ),
    )

    with pytest.raises(BudgetExceededError) as excinfo:
        launcher.submit(make_request(), dry_run=False)

    message = str(excinfo.value)
    assert "approved_cap_usd" in message
    assert "SOREN_BUDGET_GUARDRAILS" in message
    assert runner.calls == []


def test_estimated_cost_over_per_job_cap_refuses():
    runner = RecordingRunner()
    launcher = JobLauncher(HFJobsProvider(runner), approved_budget(per_job_cap_usd=5.0))

    with pytest.raises(BudgetExceededError) as excinfo:
        launcher.submit(make_request(estimated_cost_usd=7.5), dry_run=False)

    assert "per_job_cap_usd" in str(excinfo.value)
    assert runner.calls == []


def test_estimated_cost_over_approved_cap_refuses():
    report = budget_report(approved_budget(approved_cap_usd=3.0, per_job_cap_usd=5.0), 4.0)

    assert report["ok"] is False
    assert "approved cap" in str(report["reason"])


def test_require_budget_passes_within_caps():
    report = require_budget(approved_budget(), 2.0)

    assert report["ok"] is True
    assert report["estimated_cost_usd"] == 2.0


def test_shipped_budget_config_has_no_approval():
    policy = load_budget(REPO_ROOT / "configs" / "remote" / "soren_budget.yaml")

    assert policy.approved_cap_usd == 0.0
    assert policy.per_job_cap_usd == 0.0
    assert policy.currency == "USD"
    assert policy.approval_ref == ""
    assert policy.approved is False


# ---------------------------------------------------------------------------
# Dry runs never touch the runner
# ---------------------------------------------------------------------------


def test_dry_run_never_calls_runner_for_submission():
    runner = RecordingRunner()
    launcher = JobLauncher(HFJobsProvider(runner), approved_budget())

    plan = launcher.submit(make_request())

    assert plan.dry_run is True
    assert plan.record is None
    assert plan.command[:4] == ["hf", "jobs", "run", "--detach"]
    assert runner.calls == []


def test_dry_run_reports_budget_refusal_without_raising():
    runner = RecordingRunner()
    launcher = JobLauncher(HFJobsProvider(runner), BudgetPolicy())

    plan = launcher.submit(make_request())

    assert plan.budget["ok"] is False
    assert runner.calls == []


# ---------------------------------------------------------------------------
# Job records
# ---------------------------------------------------------------------------


def test_job_record_round_trips_and_validates_required_fields(tmp_path):
    record = make_record()
    record.validate()
    payload = record.to_dict()

    assert JobRecord.from_dict(payload).to_dict() == payload

    path = tmp_path / "job_record.json"
    record.save(path)
    assert JobRecord.load(path).to_dict() == payload

    without_prefix = {key: value for key, value in payload.items() if key != "checkpoint_prefix"}
    with pytest.raises(RecordValidationError):
        JobRecord.from_dict(without_prefix)
    with pytest.raises(RecordValidationError):
        JobRecord.from_dict({**payload, "status": "runningish"})
    with pytest.raises(RecordValidationError):
        JobRecord.from_dict({**payload, "config_sha256": "not-a-sha"})
    with pytest.raises(RecordValidationError):
        JobRecord.from_dict({**payload, "created_utc": "yesterday"})
    with pytest.raises(RecordValidationError):
        JobRecord.from_dict({**payload, "unexpected": "field"})


def test_job_record_rejects_bad_budget_and_prefix():
    with pytest.raises(RecordValidationError) as excinfo:
        make_record(
            budget={"currency": "USD", "approved_cap": -1, "estimated": 1.0, "actual": 0.0},
            checkpoint_prefix="s3://not-hf",
        ).validate()

    message = str(excinfo.value)
    assert "budget.approved_cap" in message
    assert "checkpoint_prefix" in message


# ---------------------------------------------------------------------------
# Provider status parsing
# ---------------------------------------------------------------------------


def test_status_parsing_from_mocked_hf_jobs_inspect():
    scheduling = parse_inspect_status(
        json.dumps([{"id": JOB_ID, "status": "SCHEDULING"}]), job_id=JOB_ID
    )
    assert scheduling.raw_status == "SCHEDULING"
    assert scheduling.record_status == "submitted"  # never assumed "running"

    running = parse_inspect_status(json.dumps({"id": JOB_ID, "status": {"stage": "RUNNING"}}))
    assert running.record_status == "running"

    completed = parse_inspect_status(json.dumps({"id": JOB_ID, "status": "COMPLETED"}))
    assert completed.record_status == "completed"

    canceled = parse_inspect_status(json.dumps({"id": JOB_ID, "status": "canceled"}))
    assert canceled.record_status == "cancelled"

    unknown = parse_inspect_status(json.dumps({"id": JOB_ID, "status": "MYSTERY_STATE"}))
    assert unknown.record_status is None
    with pytest.raises(JobLauncherError):
        unknown.require_record_status()


def test_status_parsing_rejects_bad_payloads():
    with pytest.raises(ProviderError):
        parse_inspect_status("not json")
    with pytest.raises(ProviderError):
        parse_inspect_status(json.dumps({"id": JOB_ID}))
    with pytest.raises(ProviderError):
        parse_inspect_status(json.dumps({"id": "ffffffffffffffffffffffff", "status": "RUNNING"}), job_id=JOB_ID)


def test_provider_reads_status_from_runner_output():
    runner = RecordingRunner()
    runner.queue(stdout=json.dumps({"id": JOB_ID, "status": "RUNNING"}))
    provider = HFJobsProvider(runner)

    status = provider.status(JOB_ID)

    assert status.record_status == "running"
    # huggingface_hub 0.36.2 `hf jobs inspect` has no --format flag; it prints JSON.
    assert runner.calls == [["hf", "jobs", "inspect", JOB_ID]]


def test_provider_submit_parses_job_id_from_output():
    runner = RecordingRunner()
    runner.queue(stdout=f"Job ID: {JOB_ID}\n")
    provider = HFJobsProvider(runner)

    job_id = provider.submit(make_request())

    assert job_id == JOB_ID
    command = runner.calls[0]
    assert command[command.index(IMAGE) + 1:] == [
        "python",
        "scripts/run_soren_pretrain.py",
        "--execute",
    ]


def test_parse_job_id_accepts_labelled_and_bare_ids():
    assert parse_job_id(f"Job ID: {JOB_ID}") == JOB_ID
    assert parse_job_id(f"started {JOB_ID}\n") == JOB_ID
    with pytest.raises(ProviderError):
        parse_job_id("no id here")


def test_job_id_is_validated_before_use_in_commands():
    with pytest.raises(JobLauncherError):
        build_job_inspect_command("abc; rm -rf /")


# ---------------------------------------------------------------------------
# Status refresh / cancel / retry
# ---------------------------------------------------------------------------


def test_refresh_never_marks_completed_without_artifact_verification():
    runner = RecordingRunner()
    runner.queue(stdout=json.dumps({"id": JOB_ID, "status": "COMPLETED"}))
    launcher = JobLauncher(HFJobsProvider(runner), approved_budget())
    record = make_record(status="running")

    with pytest.raises(JobLauncherError):
        launcher.refresh_record(record)
    assert record.status == "running"

    runner.queue(stdout=json.dumps({"id": JOB_ID, "status": "COMPLETED"}))
    updated = launcher.refresh_record(record, artifacts_verified=True)
    assert updated.status == "completed"


def test_cancel_only_records_provider_confirmed_state():
    runner = RecordingRunner()
    runner.queue(stdout="")
    runner.queue(stdout=json.dumps({"id": JOB_ID, "status": "CANCELED"}))
    launcher = JobLauncher(HFJobsProvider(runner), approved_budget())

    record = launcher.cancel(make_record(status="running"))

    assert record.status == "cancelled"
    assert runner.calls[0] == ["hf", "jobs", "cancel", JOB_ID]

    runner.queue(stdout="")
    runner.queue(stdout=json.dumps({"id": JOB_ID, "status": "RUNNING"}))
    with pytest.raises(JobLauncherError):
        launcher.cancel(make_record(status="running"))


def test_retry_requires_retryable_status_and_matching_identity():
    launcher = JobLauncher(HFJobsProvider(RecordingRunner()), approved_budget())

    with pytest.raises(JobLauncherError):
        launcher.retry(make_record(status="running"), make_request())

    plan = launcher.retry(make_record(status="failed"), make_request())
    assert plan.dry_run is True

    with pytest.raises(JobLauncherError):
        launcher.retry(
            make_record(status="failed"),
            make_request(checkpoint_prefix="hf://buckets/other/run-2"),
        )


# ---------------------------------------------------------------------------
# Resume requires a verified checkpoint
# ---------------------------------------------------------------------------


def test_resume_refused_unless_checkpoint_verification_passes(tmp_path):
    runner = RecordingRunner()
    launcher = JobLauncher(HFJobsProvider(runner), approved_budget())
    record = make_record(status="failed")
    resume_request = make_request(resume_from=f"{PREFIX}/step-100")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.pt").write_bytes(b"weights")

    # No COMPLETED marker yet: refused and the runner is never invoked.
    with pytest.raises(ResumeNotAllowedError):
        launcher.resume(record, resume_request, checkpoint_dir=checkpoint)
    assert runner.calls == []

    # A record that is not failed/cancelled is refused even with a verified checkpoint.
    ready_checkpoint(checkpoint)
    with pytest.raises(ResumeNotAllowedError):
        launcher.resume(make_record(status="running"), resume_request, checkpoint_dir=checkpoint)

    plan = launcher.resume(record, resume_request, checkpoint_dir=checkpoint)
    assert plan.dry_run is True
    assert plan.request.resume_from == f"{PREFIX}/step-100"
    assert runner.calls == []

    # A tampered file invalidates the marker and the resume is refused again.
    (checkpoint / "model.pt").write_bytes(b"tampered")
    with pytest.raises(ResumeNotAllowedError):
        launcher.resume(record, resume_request, checkpoint_dir=checkpoint)


# ---------------------------------------------------------------------------
# Token safety
# ---------------------------------------------------------------------------


def test_token_never_appears_in_commands_or_logs(monkeypatch):
    token = "hf_" + "A1b2C3d4E5f6G7h8I9j0"
    monkeypatch.setenv("HF_TOKEN", token)
    runner = RecordingRunner()
    provider = HFJobsProvider(runner)

    command = build_job_run_command(make_request())
    assert all(token not in part for part in command)

    with pytest.raises(JobLauncherError):
        build_job_run_command(make_request(command=("python", "train.py", f"--token={token}")))

    runner.queue(stdout=f"using token {token}\nstep loss 1.0\n")
    logs = provider.logs(JOB_ID)

    assert token not in logs
    assert "step loss 1.0" in logs


# ---------------------------------------------------------------------------
# Declarative job config
# ---------------------------------------------------------------------------


def test_shipped_job_config_is_a_dry_run_template():
    job = load_job_config(REPO_ROOT / "configs" / "remote" / "soren_hf_job.yaml")

    assert job.provider == "huggingface_jobs"
    assert job.hardware_flavor == "a100-large"
    assert job.gpu_count == 1
    assert job.checkpoint_prefix.startswith("hf://buckets/")
    assert job.estimated_cost_usd == 0.0
    with pytest.raises(JobLauncherError):
        validate_image_for_execution(job.image)
    assert validate_image_for_execution(IMAGE) == IMAGE


# ---------------------------------------------------------------------------
# scripts/run_soren_pretrain.py
# ---------------------------------------------------------------------------


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    data_path = tmp_path / "train.pkl"
    data_path.write_bytes(b"placeholder")
    config = tmp_path / "train.yaml"
    config.write_text(
        "data_path: \"" + data_path.as_posix() + "\"\n"
        "steps: 2\n"
        "batch_size: 1\n"
        "precision: fp32\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "dataset_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "soren.dataset_manifest.v1",
                "dataset_id": "soren-pretrain",
                "revision": "abc123",
                "sources": [{"uri": "hf://datasets/acme/soren", "license": "mit", "sha256": "ab" * 32}],
                "splits": {"train": 10, "validation": 1, "test": 1},
                "dedup_report_sha256": "cd" * 32,
                "contamination_report_sha256": "ef" * 32,
                "token_count_by_domain": {"web": 100},
                "license_matrix_sha256": "12" * 32,
            }
        ),
        encoding="utf-8",
    )
    budget = tmp_path / "budget.yaml"
    budget.write_text(
        "approved_cap_usd: 0\nper_job_cap_usd: 0\ncurrency: USD\napproval_ref: \"\"\n",
        encoding="utf-8",
    )
    return config, manifest, budget, data_path


def _cli_args(config: Path, manifest: Path, budget: Path, output: Path) -> list[str]:
    return [
        "--config", str(config),
        "--data-manifest", str(manifest),
        "--output-dir", str(output),
        "--job-config", str(REPO_ROOT / "configs" / "remote" / "soren_hf_job.yaml"),
        "--budget", str(budget),
    ]


def test_pretrain_cli_refuses_missing_and_unverified_manifest(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pretrain, "build_soren_125m", lambda: (None, TINY_SOREN_CONFIG))
    config, manifest, budget, _data = _write_inputs(tmp_path)
    output = tmp_path / "out"

    code = pretrain.main(["--config", str(config), "--data-manifest", str(tmp_path / "missing.json"),
                          "--output-dir", str(output), "--budget", str(budget)])
    assert code == 2
    assert "not found" in capsys.readouterr().err

    bad_manifest = tmp_path / "bad_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["schema"] = "something.else"
    bad_manifest.write_text(json.dumps(payload), encoding="utf-8")
    code = pretrain.main(["--config", str(config), "--data-manifest", str(bad_manifest),
                          "--output-dir", str(output), "--budget", str(budget)])
    assert code == 2
    assert "failed verification" in capsys.readouterr().err


def test_pretrain_cli_dry_run_prints_plan_without_side_effects(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pretrain, "build_soren_125m", lambda: (None, TINY_SOREN_CONFIG))
    config, manifest, budget, _data = _write_inputs(tmp_path)
    output = tmp_path / "out"

    code = pretrain.main(_cli_args(config, manifest, budget, output) + ["--json"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["model"]["parameter_count"] == TINY_SOREN_CONFIG.param_estimate()
    assert plan["hardware"]["requires_cuda"] is True
    assert plan["checkpoint_prefix"].startswith("hf://buckets/")
    assert plan["budget"]["ok"] is False
    assert not output.exists()


def test_pretrain_cli_execute_refuses_on_cpu(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pretrain, "build_soren_125m", lambda: (None, TINY_SOREN_CONFIG))
    monkeypatch.setattr(pretrain.torch.cuda, "is_available", lambda: False)
    config, manifest, budget, _data = _write_inputs(tmp_path)

    code = pretrain.main(_cli_args(config, manifest, budget, tmp_path / "out") + ["--execute"])

    assert code == 2
    assert "CUDA GPU" in capsys.readouterr().err


def test_pretrain_cli_execute_requires_approved_budget(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pretrain, "build_soren_125m", lambda: (None, TINY_SOREN_CONFIG))
    monkeypatch.setattr(pretrain.torch.cuda, "is_available", lambda: True)
    config, manifest, budget, _data = _write_inputs(tmp_path)

    code = pretrain.main(_cli_args(config, manifest, budget, tmp_path / "out") + ["--execute"])

    assert code == 2
    assert "No remote compute budget" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# train_loop CPU smoke path for the Soren architecture
# ---------------------------------------------------------------------------


def test_train_loop_smoke_trains_soren_architecture_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))
    samples = []
    for _ in range(4):
        tokens = torch.randint(0, TINY_SOREN_CONFIG.vocab_size, (8,))
        samples.append((tokens, tokens.clone()))
    dataset = {
        "samples": samples,
        "vocab_size": TINY_SOREN_CONFIG.vocab_size,
        "context_length": TINY_SOREN_CONFIG.context_length,
        "tokenizer_path": "",
    }
    data_path = tmp_path / "train.pt"
    torch.save(dataset, data_path)

    final_path, _model, losses = train(
        data_path=data_path,
        output_dir=tmp_path / "checkpoints",
        steps=2,
        batch_size=2,
        checkpoint_interval=2,
        lr=1e-3,
        warmup_steps=1,
        architecture_config=TINY_SOREN_CONFIG,
        precision="fp32",
    )

    assert final_path.is_file()
    assert len(losses) == 2
    assert all(loss == loss for loss in losses)  # finite (no NaN)

    # Resume from the Soren checkpoint through the Veyra-007 checkpoint loader.
    resumed_path, _model, resumed_losses = train(
        data_path=data_path,
        output_dir=tmp_path / "checkpoints-resumed",
        steps=1,
        batch_size=2,
        checkpoint_interval=2,
        lr=1e-3,
        warmup_steps=1,
        resume_from=final_path,
        precision="fp32",
    )

    assert resumed_path.is_file()
    assert len(resumed_losses) == 3  # resumed from step 2, trained one more step

