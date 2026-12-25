"""Tests for hf CLI capability detection (WP36)."""
from __future__ import annotations

import json

import pytest

from ml.training.checkpoint_hub import (
    CheckpointNotReadyError,
    build_sync_command,
    compute_manifest,
    sync_checkpoint,
    write_completed_marker,
)
from ml.training.hf_cli import (
    HFCapabilities,
    HFCapabilityError,
    RecordingRunner,
    detect_capabilities,
    require_capabilities,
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

# Captured from the installed huggingface_hub 0.36.2 `hf --help`.
OLDER_HF_HELP = """\
usage: hf <command> [<args>]

positional arguments:
  {auth,cache,download,jobs,repo,repo-files,upload,upload-large-folder,env,version,lfs-enable-largefiles,lfs-multipart-upload}
                        hf command helpers
    auth                Manage authentication (login, logout, etc.).
    cache               Manage local cache directory.
    download            Download files from the Hub
    jobs                Run and manage Jobs on the Hub.
    repo                Manage repos on the Hub.
    repo-files          Manage files in a repo on the Hub.
    upload              Upload a file or a folder to the Hub. Recommended for
                        single-commit uploads.
    upload-large-folder
                        Upload a large folder to the Hub. Recommended for
                        resumable uploads.
    env                 Print information about the environment.
    version             Print information about the hf version.

options:
  -h, --help            show this help message and exit
"""

# Representative newer (2.x) `hf --help` exposing `repos` and `buckets`.
NEWER_HF_HELP = """\
usage: hf [--version] [--help] <command> [<args>]

positional arguments:
  {auth,cache,download,jobs,repo,repo-files,upload,upload-large-folder,env,version,repos,buckets}
                        hf command helpers
    auth                Manage authentication (login, logout, etc.).
    repo                Manage repos on the Hub.
    repos               Manage repos on the Hub (create, list, delete, etc.).
    buckets             Manage buckets on the Hub (create, sync, list, etc.).

options:
  -h, --help            show this help message and exit
"""


def _ready_checkpoint(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.bin").write_bytes(b"weights")
    write_completed_marker(root, compute_manifest(root))
    return root


def _runner(help_text: str, **kwargs) -> RecordingRunner:
    return RecordingRunner(help_stdout=help_text, **kwargs)


def test_detect_capabilities_parses_older_help():
    runner = _runner(OLDER_HF_HELP)

    caps = detect_capabilities(runner)

    assert runner.calls == [["hf", "--help"]]
    assert caps.supports_repos_create is False
    assert caps.supports_repo_create is True
    assert caps.supports_buckets is False
    assert "repo" in caps.raw_help


def test_detect_capabilities_parses_newer_help():
    runner = _runner(NEWER_HF_HELP)

    caps = detect_capabilities(runner)

    assert runner.calls == [["hf", "--help"]]
    assert caps.supports_repos_create is True
    assert caps.supports_repo_create is True
    assert caps.supports_buckets is True
    assert "buckets" in caps.raw_help


def test_detect_capabilities_handles_failed_probe():
    caps = detect_capabilities(_runner("", help_returncode=1))

    assert caps == HFCapabilities()


def test_require_capabilities_names_missing_commands_and_upgrade():
    caps = detect_capabilities(_runner(OLDER_HF_HELP))

    with pytest.raises(HFCapabilityError) as error:
        require_capabilities(caps, ("buckets",))

    message = str(error.value)
    assert "hf buckets" in message
    assert "huggingface_hub" in message
    assert "supports_buckets=False" in message
    assert require_capabilities(caps, ("repo_create",)) is caps


def test_sync_is_refused_when_buckets_unsupported(tmp_path):
    root = _ready_checkpoint(tmp_path)
    runner = _runner(OLDER_HF_HELP, stdout="unexpected sync")

    with pytest.raises(HFCapabilityError, match="hf buckets"):
        sync_checkpoint(root, DEST_URI, runner=runner, dry_run=False)

    assert runner.calls == [["hf", "--help"]]
    assert not any("sync" in part for call in runner.calls for part in call)


def test_dry_run_sync_also_refuses_without_buckets(tmp_path):
    root = _ready_checkpoint(tmp_path)
    runner = _runner(OLDER_HF_HELP)

    with pytest.raises(HFCapabilityError, match="hf buckets"):
        sync_checkpoint(root, DEST_URI, runner=runner, dry_run=True)

    assert runner.calls == [["hf", "--help"]]


def test_sync_dry_run_verifies_capabilities_without_executing_sync(tmp_path):
    root = _ready_checkpoint(tmp_path)
    runner = _runner(NEWER_HF_HELP)

    result = sync_checkpoint(root, DEST_URI, runner=runner, dry_run=True, allow_delete=True)

    assert runner.calls == [["hf", "--help"]]
    assert result["executed"] is False
    assert result["command"] == ["hf", "buckets", "sync", str(root), DEST_URI]
    assert "--delete" not in result["command"]
    assert result["capabilities"] == "supports_repos_create=True, supports_repo_create=True, supports_buckets=True"


def test_build_sync_command_requires_bucket_capability_when_supplied(tmp_path):
    root = _ready_checkpoint(tmp_path)
    older = detect_capabilities(_runner(OLDER_HF_HELP))

    with pytest.raises(HFCapabilityError, match="hf buckets"):
        build_sync_command(root, DEST_URI, capabilities=older)


def test_marker_guard_still_precedes_capability_probe(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "model.bin").write_bytes(b"weights")
    runner = _runner(OLDER_HF_HELP)

    with pytest.raises(CheckpointNotReadyError, match="completion marker"):
        sync_checkpoint(root, DEST_URI, runner=runner, dry_run=False)

    assert runner.calls == []


def test_older_cli_emits_repo_create_with_repo_type():
    caps = detect_capabilities(_runner(OLDER_HF_HELP))

    commands = build_commands("acme", capabilities=caps)

    assert commands == [
        ["hf", "repo", "create", f"acme/{MODEL_REPO}", "--repo-type", "model", "--private"],
        ["hf", "repo", "create", f"acme/{DATASET_REPO}", "--repo-type", "dataset", "--private"],
    ]


def test_newer_cli_emits_repos_create_with_type():
    caps = detect_capabilities(_runner(NEWER_HF_HELP))

    commands = build_commands("acme", capabilities=caps)

    assert commands == [
        ["hf", "repos", "create", f"acme/{MODEL_REPO}", "--type", "model", "--private"],
        ["hf", "repos", "create", f"acme/{DATASET_REPO}", "--type", "dataset", "--private"],
        ["hf", "buckets", "create", f"acme/{TRAINING_BUCKET}"],
        ["hf", "buckets", "create", f"acme/{BACKUP_BUCKET}"],
    ]


def test_create_script_dry_run_reports_older_capabilities_and_capability_error(capsys):
    runner = _runner(OLDER_HF_HELP)

    assert create_main(["--namespace", "acme"], runner=runner) == 2

    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert "supports_repo_create=True" in out
    assert "supports_buckets=False" in out
    assert "hf repo create acme/soren-models --repo-type model --private" in out
    assert "hf repo create acme/soren-datasets --repo-type dataset --private" in out
    assert "hf buckets create" not in out
    assert "hf buckets" in err
    assert "huggingface_hub" in err
    assert runner.calls == [["hf", "--help"]]


def test_create_script_repos_only_allows_older_cli(capsys):
    runner = _runner(OLDER_HF_HELP)

    assert create_main(["--namespace", "acme", "--repos-only", "--execute"], runner=runner) == 0

    assert runner.calls == [
        ["hf", "--help"],
        ["hf", "auth", "whoami"],
        ["hf", "repo", "create", f"acme/{MODEL_REPO}", "--repo-type", "model", "--private"],
        ["hf", "repo", "create", f"acme/{DATASET_REPO}", "--repo-type", "dataset", "--private"],
    ]
    assert "hf buckets" not in " ".join(" ".join(call) for call in runner.calls)


def test_create_script_execute_refuses_buckets_on_older_cli_without_broken_command(capsys):
    runner = _runner(OLDER_HF_HELP)

    assert create_main(["--namespace", "acme", "--execute"], runner=runner) == 2

    err = capsys.readouterr().err
    assert "hf buckets" in err
    assert "--repos-only" in err
    assert not any("buckets" in call for call in runner.calls)
    assert ["hf", "repo", "create", f"acme/{MODEL_REPO}", "--repo-type", "model", "--private"] in runner.calls


def test_no_token_strings_in_capability_output(tmp_path, capsys, monkeypatch):
    token = "hf_" + "b" * 30
    monkeypatch.setenv("HF_TOKEN", token)
    help_text = f"{OLDER_HF_HELP}\n# token={token} --token {token}"
    root = _ready_checkpoint(tmp_path)
    sync_runner = _runner(help_text)

    with pytest.raises(HFCapabilityError) as error:
        sync_checkpoint(root, DEST_URI, runner=sync_runner, dry_run=False)

    create_runner = _runner(help_text)
    assert create_main(["--namespace", "acme"], runner=create_runner) == 2

    captured = capsys.readouterr()
    all_output = " ".join([str(error.value), captured.out, captured.err, json.dumps(sync_runner.calls), json.dumps(create_runner.calls)])
    assert token not in all_output
    assert "***" in detect_capabilities(_runner(help_text)).raw_help
