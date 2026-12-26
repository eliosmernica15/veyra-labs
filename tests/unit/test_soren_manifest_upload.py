"""Tests for the WP44 Soren manifest upload script (offline, RecordingRunner)."""
from __future__ import annotations

import hashlib
import json

import pytest

from ml.training.hf_cli import RecordingRunner
from scripts.upload_soren_manifests import (
    DATASET_REPO,
    GENERATED_RELPATH,
    MAX_FILE_BYTES,
    ManifestUploadError,
    build_artifact_hashes,
    build_upload_command,
    collect_bundle,
    find_secret_patterns,
    is_allowlisted,
    serialize_artifact_hashes,
    sha256_file,
    upload_bundle,
    validate_bundle_file,
    main,
)

ALLOWLISTED_DOCS = [
    "docs/soren/SOREN_SCHEMAS.md",
    "docs/soren/SOREN_RELEASE_LIFECYCLE.md",
    "docs/soren/SOREN_BUDGET_GUARDRAILS.md",
    "docs/SOREN_PROGRESS_REPORT.md",
    "docs/SOREN_BASELINE_AUDIT.md",
]


def _fixture_root(tmp_path):
    """A minimal repo-shaped fixture: allowlisted files, decoys, and artifacts."""
    root = tmp_path / "repo"
    files = {
        **{rel: f"# {rel}\ncontent\n" for rel in ALLOWLISTED_DOCS},
        "configs/remote/soren_budget.yaml": "approved_cap_usd: 0\nper_job_cap_usd: 0\n",
        "configs/remote/soren_hf_job.yaml": "provider: huggingface_jobs\njob_name: t\n",
        "configs/soren/eval_policy.yaml": "min_samples: 1\n",
        # Decoys that must never enter the bundle.
        "docs/soren/OTHER.md": "not allowlisted\n",
        "docs/OTHER.md": "not allowlisted\n",
        "configs/other.yaml": "nope: true\n",
        "configs/remote/notes.txt": "not yaml\n",
        "configs/soren/dataset_manifest.yaml.example": "example: true\n",
        "scripts/evil.py": "print('nope')\n",
        ".env": "SHOULD_NOT_SHIP=1\n",
        "checkpoints/checkpoint_step_10.pt": b"weights-bytes",
        "checkpoints/meta/metadata.json": '{"step": 10}\n',
        "datasets/processed/train.pkl": b"dataset-bytes",
        "datasets/raw/sample.txt": "sample\n",
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    return root


def _artifact_paths(root):
    return [
        "checkpoints/checkpoint_step_10.pt",
        "checkpoints/meta/metadata.json",
        "datasets/processed/train.pkl",
        "datasets/raw/sample.txt",
    ]


def test_bundle_selection_only_allowlisted_paths(tmp_path):
    root = _fixture_root(tmp_path)

    entries = collect_bundle(root, artifact_paths=_artifact_paths(root), source_commit="abc123")

    repo_paths = [entry.repo_path for entry in entries]
    # Generated artifact hashes plus exactly the allowlisted sources.
    assert GENERATED_RELPATH in repo_paths
    for rel in ALLOWLISTED_DOCS:
        assert f"manifests/{rel}" in repo_paths
    assert "manifests/configs/remote/soren_budget.yaml" in repo_paths
    assert "manifests/configs/remote/soren_hf_job.yaml" in repo_paths
    assert "manifests/configs/soren/eval_policy.yaml" in repo_paths
    assert len(entries) == len(ALLOWLISTED_DOCS) + 3 + 1

    for entry in entries:
        source_rel = entry.repo_path.removeprefix("manifests/")
        assert entry.repo_path.startswith("manifests/")
        assert ".." not in entry.repo_path.split("/")
        if not entry.generated:
            assert is_allowlisted(source_rel)
            assert entry.sha256 == sha256_file(entry.source_path)
            assert entry.size == entry.source_path.stat().st_size

    for decoy in (
        "manifests/docs/soren/OTHER.md",
        "manifests/docs/OTHER.md",
        "manifests/configs/other.yaml",
        "manifests/configs/remote/notes.txt",
        "manifests/configs/soren/dataset_manifest.yaml.example",
        "manifests/scripts/evil.py",
        "manifests/.env",
        # Artifact payloads themselves are hashed, never uploaded.
        "manifests/checkpoints/checkpoint_step_10.pt",
        "manifests/datasets/processed/train.pkl",
    ):
        assert decoy not in repo_paths


def test_is_allowlisted_edges():
    assert is_allowlisted("docs/soren/SOREN_SCHEMAS.md")
    assert is_allowlisted("configs/remote/soren_budget.yaml")
    assert is_allowlisted("configs/soren/eval_policy.yaml")
    assert is_allowlisted(GENERATED_RELPATH)
    assert not is_allowlisted("configs/remote/nested/deep.yaml")
    assert not is_allowlisted("configs/remote/notes.txt")
    assert not is_allowlisted("../docs/soren/SOREN_SCHEMAS.md")
    assert not is_allowlisted("docs/soren/SOREN_SCHEMAS.md.bak")
    assert not is_allowlisted("")


@pytest.mark.parametrize(
    "secret_text",
    [
        "token = hf_" + "a" * 30,
        "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n-----END OPENSSH PRIVATE KEY-----",
        'api_key = "super-secret-value-123"',
        "password: hunter2-hunter2",
        "ghp_" + "b" * 30,
        "sk-" + "c" * 30,
        "AKIAIOSFODNN7EXAMPLE",
        "Authorization: Bearer " + "d" * 32,
    ],
)
def test_secret_patterns_are_detected(secret_text):
    assert find_secret_patterns(secret_text)


def test_secret_bearing_bundle_file_is_refused_without_leaking_value(tmp_path):
    root = _fixture_root(tmp_path)
    secret = "hf_" + "e" * 30
    target = root / "docs/soren/SOREN_SCHEMAS.md"
    target.write_text(f"# leaked {secret}\n", encoding="utf-8")

    with pytest.raises(ManifestUploadError) as error:
        collect_bundle(root, artifact_paths=_artifact_paths(root), source_commit="x")

    assert secret not in str(error.value)
    assert "hf_token" in str(error.value)


def test_oversized_file_is_refused(tmp_path):
    root = _fixture_root(tmp_path)
    target = root / "configs/soren/eval_policy.yaml"
    with target.open("wb") as handle:
        handle.truncate(MAX_FILE_BYTES + 1)

    with pytest.raises(ManifestUploadError, match="exceeds"):
        validate_bundle_file(target, "configs/soren/eval_policy.yaml")
    with pytest.raises(ManifestUploadError, match="exceeds"):
        collect_bundle(root, artifact_paths=_artifact_paths(root), source_commit="x")


def test_non_allowlisted_file_validation_is_refused(tmp_path):
    root = _fixture_root(tmp_path)
    decoy = root / "docs/soren/OTHER.md"
    with pytest.raises(ManifestUploadError, match="non-allowlisted"):
        validate_bundle_file(decoy, "docs/soren/OTHER.md")


def test_dry_run_executes_nothing_with_recording_runner(tmp_path, capsys):
    root = _fixture_root(tmp_path)
    entries = collect_bundle(root, artifact_paths=_artifact_paths(root), source_commit="x")
    runner = RecordingRunner()

    result = upload_bundle(entries, execute=False, runner=runner)

    assert runner.calls == []
    assert result["executed"] is False
    assert result["results"] == []
    out = capsys.readouterr().out
    for entry in entries:
        assert entry.sha256 in out
        assert entry.repo_path in out


def test_main_dry_run_executes_nothing(tmp_path, capsys):
    root = _fixture_root(tmp_path)
    runner = RecordingRunner()

    assert main([], runner=runner, root=root) == 0

    assert runner.calls == []
    assert "dry-run" in capsys.readouterr().out


def test_execute_mode_uploads_each_entry_with_hf_upload_argv(tmp_path):
    root = _fixture_root(tmp_path)
    entries = collect_bundle(root, artifact_paths=_artifact_paths(root), source_commit="x")
    runner = RecordingRunner()

    result = upload_bundle(entries, execute=True, runner=runner)

    assert result["executed"] is True
    assert runner.calls[0] == ["hf", "auth", "whoami"]
    upload_calls = runner.calls[1:]
    assert len(upload_calls) == len(entries)
    for entry, call in zip(entries, upload_calls):
        assert call[:3] == ["hf", "upload", DATASET_REPO]
        assert call[4] == entry.repo_path
        assert call[5:] == ["--repo-type", "dataset"]
        assert "--token" not in call
        assert all(entry.sha256 != part for part in call)
    generated_call = upload_calls[0]  # sorted first: manifests/artifact_hashes.json
    assert generated_call[2:] == [
        DATASET_REPO,
        generated_call[3],
        GENERATED_RELPATH,
        "--repo-type",
        "dataset",
    ]


def test_build_upload_command_exact_argv(tmp_path):
    command = build_upload_command(tmp_path / "artifact_hashes.json", GENERATED_RELPATH)
    assert command == [
        "hf",
        "upload",
        DATASET_REPO,
        str(tmp_path / "artifact_hashes.json"),
        GENERATED_RELPATH,
        "--repo-type",
        "dataset",
    ]


def test_artifact_hashes_generation_is_deterministic(tmp_path):
    root = _fixture_root(tmp_path)
    paths = _artifact_paths(root)

    first = build_artifact_hashes(root, paths, source_commit="deadbeef")
    second = build_artifact_hashes(root, list(reversed(paths)), source_commit="deadbeef")

    assert first == second
    assert serialize_artifact_hashes(first) == serialize_artifact_hashes(second)
    assert first["schema"] == "soren.artifact_hashes.v1"
    assert first["source_commit"] == "deadbeef"
    assert first["file_count"] == len(paths)
    assert first["total_bytes"] == sum((root / p).stat().st_size for p in paths)
    assert [f["path"] for f in first["files"]] == sorted(paths)
    for entry in first["files"]:
        assert entry["sha256"] == hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest()
        assert len(entry["sha256"]) == 64
        assert entry["size"] == (root / entry["path"]).stat().st_size


def test_generated_entry_content_matches_artifact_hashes(tmp_path):
    root = _fixture_root(tmp_path)
    entries = collect_bundle(
        root, artifact_paths=_artifact_paths(root), source_commit="cafe1234"
    )
    generated = [e for e in entries if e.generated]
    assert len(generated) == 1
    payload = json.loads(generated[0].content_bytes.decode("utf-8"))
    assert payload["source_commit"] == "cafe1234"
    assert [f["path"] for f in payload["files"]] == sorted(_artifact_paths(root))
    assert generated[0].sha256 == hashlib.sha256(generated[0].content_bytes).hexdigest()
    assert generated[0].size == len(generated[0].content_bytes)


def test_execute_failure_stops_and_redacts(tmp_path):
    root = _fixture_root(tmp_path)
    entries = collect_bundle(root, artifact_paths=_artifact_paths(root), source_commit="x")
    token = "hf_" + "f" * 30
    runner = RecordingRunner(returncode=1, stderr=f"boom {token}")

    with pytest.raises(ManifestUploadError) as error:
        upload_bundle(entries, execute=True, runner=runner)

    # whoami is the first call and fails, so no upload is attempted.
    assert token not in str(error.value)
    assert runner.calls == [["hf", "auth", "whoami"]]
