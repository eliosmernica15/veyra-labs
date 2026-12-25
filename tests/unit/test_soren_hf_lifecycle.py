"""Tests for the Hugging Face artifact lifecycle (WP05)."""
from __future__ import annotations

import hashlib
import json

import pytest

from ml.training.checkpoint_hub import (
    COMPLETED_MARKER,
    CheckpointHubError,
    CheckpointNotReadyError,
    CheckpointSyncError,
    RecordingRunner,
    build_sync_command,
    compute_manifest,
    manifest_sha256,
    redact_command,
    redact_text,
    sync_checkpoint,
    verify_checkpoint,
    write_completed_marker,
)
from scripts.create_soren_hub_repos import (
    BACKUP_BUCKET,
    DATASET_REPO,
    MODEL_REPO,
    TRAINING_BUCKET,
    build_commands,
    main as create_main,
)

DEST_URI = "hf://buckets/acme/soren-training/checkpoints/step-1"


def _checkpoint(tmp_path):
    root = tmp_path / "checkpoint"
    (root / "nested").mkdir(parents=True)
    (root / "model.bin").write_bytes(b"weights")
    (root / "nested" / "optimizer.pt").write_bytes(b"optimizer")
    (root / "config.json").write_text('{"step": 1}', encoding="utf-8")
    return root


def _ready_checkpoint(tmp_path):
    root = _checkpoint(tmp_path)
    manifest = compute_manifest(root)
    write_completed_marker(root, manifest)
    return root, manifest


def test_manifest_is_sorted_and_deterministic(tmp_path):
    root = _checkpoint(tmp_path)

    first = compute_manifest(root)
    second = compute_manifest(root)

    assert first == second
    paths = [entry["path"] for entry in first["files"]]
    assert paths == sorted(paths)
    assert paths == ["config.json", "model.bin", "nested/optimizer.pt"]
    entries = {entry["path"]: entry for entry in first["files"]}
    assert entries["model.bin"]["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert entries["model.bin"]["size"] == len(b"weights")


def test_tampered_and_missing_files_are_detected(tmp_path):
    root, _ = _ready_checkpoint(tmp_path)
    assert verify_checkpoint(root) == (True, [])

    (root / "model.bin").write_bytes(b"weightz")  # same size, different content
    ok, problems = verify_checkpoint(root)

    assert not ok
    assert "sha256 mismatch: model.bin" in problems

    (root / "nested" / "optimizer.pt").unlink()
    ok, problems = verify_checkpoint(root)

    assert not ok
    assert "missing file: nested/optimizer.pt" in problems


def test_upload_is_refused_without_completed_marker(tmp_path):
    root = _checkpoint(tmp_path)
    runner = RecordingRunner()

    with pytest.raises(CheckpointNotReadyError, match="completion marker"):
        sync_checkpoint(root, DEST_URI, runner=runner)

    assert runner.calls == []


def test_dry_run_builds_command_but_executes_nothing(tmp_path):
    root, manifest = _ready_checkpoint(tmp_path)
    runner = RecordingRunner()

    result = sync_checkpoint(root, DEST_URI, runner=runner)

    assert runner.calls == [["hf", "--help"]]
    assert result["executed"] is False
    assert result["dry_run"] is True
    assert result["command"] == ["hf", "buckets", "sync", str(root), DEST_URI]
    assert result["manifest_sha256"] == manifest_sha256(manifest)


def test_delete_only_with_explicit_opt_in_on_a_real_run(tmp_path):
    root, _ = _ready_checkpoint(tmp_path)

    assert "--delete" not in build_sync_command(root, DEST_URI, dry_run=True, allow_delete=True)
    assert "--delete" not in build_sync_command(root, DEST_URI, dry_run=False, allow_delete=False)
    assert "--delete" in build_sync_command(root, DEST_URI, dry_run=False, allow_delete=True)

    dry_runner = RecordingRunner()
    result = sync_checkpoint(root, DEST_URI, runner=dry_runner, dry_run=True, allow_delete=True)
    assert "--delete" not in result["command"]
    # Dry-run may only probe CLI capabilities; it must never execute a sync.
    assert not any("sync" in part for call in dry_runner.calls for part in call)

    additive_runner = RecordingRunner()
    sync_checkpoint(root, DEST_URI, runner=additive_runner, dry_run=False)
    additive_sync = [call for call in additive_runner.calls if "sync" in call]
    assert additive_sync and "--delete" not in additive_sync[0]

    delete_runner = RecordingRunner()
    sync_checkpoint(root, DEST_URI, runner=delete_runner, dry_run=False, allow_delete=True)
    delete_sync = [call for call in delete_runner.calls if "sync" in call]
    assert delete_sync == [["hf", "buckets", "sync", str(root), DEST_URI, "--delete"]]


def test_token_like_values_never_appear_in_recorded_output(tmp_path, monkeypatch):
    token = "hf_" + "a" * 30
    monkeypatch.setenv("HF_TOKEN", token)
    root, _ = _ready_checkpoint(tmp_path)
    runner = RecordingRunner(stdout=f"using token {token}", stderr=f"HF_TOKEN={token}")

    result = sync_checkpoint(root, DEST_URI, runner=runner, dry_run=False)

    assert token not in json.dumps(runner.calls)
    assert token not in json.dumps(result)
    assert "***" in result["stdout"]
    assert token not in redact_command(["hf", "auth", "login", "--token", token])[4]
    assert token not in redact_text(f"HF_TOKEN={token}")

    failing = RecordingRunner(returncode=1, stderr=f"boom {token}")
    with pytest.raises(CheckpointSyncError) as error:
        sync_checkpoint(root, DEST_URI, runner=failing, dry_run=False)
    assert token not in str(error.value)
    assert token not in error.value.stderr


def test_create_script_dry_run_lists_commands_without_running(capsys):
    runner = RecordingRunner()

    assert create_main(["--namespace", "acme"], runner=runner) == 0

    assert runner.calls == [["hf", "--help"]]
    output = capsys.readouterr().out
    assert "detected capabilities" in output
    expected = [
        ["hf", "auth", "whoami"],
        ["hf", "repos", "create", f"acme/{MODEL_REPO}", "--type", "model", "--private"],
        ["hf", "repos", "create", f"acme/{DATASET_REPO}", "--type", "dataset", "--private"],
        ["hf", "buckets", "create", f"acme/{TRAINING_BUCKET}"],
        ["hf", "buckets", "create", f"acme/{BACKUP_BUCKET}"],
    ]
    assert build_commands("acme") == expected[1:]
    for command in expected:
        assert " ".join(command) in output


def test_create_script_fails_clearly_when_auth_check_fails(capsys):
    runner = RecordingRunner(returncode=1, stderr="not logged in")

    assert create_main(["--namespace", "acme", "--execute"], runner=runner) == 2

    assert runner.calls == [["hf", "--help"], ["hf", "auth", "whoami"]]
    error = capsys.readouterr().err
    assert "Not logged in to Hugging Face" in error
    assert "hf auth login" in error


def test_create_script_execute_runs_auth_then_every_command():
    runner = RecordingRunner()

    assert create_main(["--namespace", "acme", "--execute"], runner=runner) == 0

    assert runner.calls == [["hf", "--help"], ["hf", "auth", "whoami"], *build_commands("acme")]


def test_marker_is_not_written_when_a_file_fails_verification(tmp_path):
    root = _checkpoint(tmp_path)
    manifest = compute_manifest(root)
    (root / "model.bin").write_bytes(b"changed")  # same size, different content

    with pytest.raises(CheckpointHubError, match="Refusing to write completion marker"):
        write_completed_marker(root, manifest)

    assert not (root / COMPLETED_MARKER).exists()
