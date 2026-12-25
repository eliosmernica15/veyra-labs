#!/usr/bin/env python3
"""CPU fault-injection tests for Soren checkpoint/resume (WP32, plan §8.5).

Every scenario uses tiny CPU checkpoints and a local filesystem mirror for the
Hugging Face bucket; no network or GPU is used. ``RecordingRunner`` stands in
for the ``hf buckets sync`` CLI so upload interruption is deterministic.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from ml.models.veyra007_008 import Veyra007Config
from ml.training.train_loop import train
from ml.training.checkpoint_hub import (
    COMPLETED_MARKER,
    SCHEMA_VERSION,
    CheckpointHubError,
    CheckpointNotReadyError,
    CheckpointSyncError,
    RecordingRunner,
    compute_manifest,
    sync_checkpoint,
    verify_checkpoint,
    write_completed_marker,
)
from ml.training.distributed.launcher import (
    DistributedError,
    TopologyMismatchError,
    load_distributed_checkpoint,
    save_distributed_checkpoint,
)

DEST_URI = "hf://buckets/acme/soren-training/runs/fault-injection/step-2"
VOCAB_SIZE = 16
CONTEXT_LENGTH = 8


@pytest.fixture(autouse=True)
def _cpu_training(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))


def _shard_checkpoint(root: Path, *, complete: bool = True) -> dict:
    """Write a two-shard checkpoint and return the manifest of the intended write."""
    root.mkdir(parents=True, exist_ok=True)
    config = b'{"step": 2}\n'
    shard_1 = b"A" * 128
    shard_2 = b"B" * 128
    (root / "config.json").write_bytes(config)
    (root / "model-00001-of-00002.safetensors").write_bytes(shard_1)
    (root / "model-00002-of-00002.safetensors").write_bytes(
        shard_2 if complete else shard_2[:40]
    )
    payload = {
        "config.json": config,
        "model-00001-of-00002.safetensors": shard_1,
        "model-00002-of-00002.safetensors": shard_2,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "files": [
            {
                "path": name,
                "sha256": hashlib.sha256(blob).hexdigest(),
                "size": len(blob),
            }
            for name, blob in sorted(payload.items())
        ],
    }


def _publish_ready(root: Path, manifest: dict | None = None) -> dict:
    manifest = compute_manifest(root) if manifest is None else manifest
    write_completed_marker(root, manifest)
    return manifest


def _tiny_config() -> Veyra007Config:
    return Veyra007Config(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        embed_dim=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        intermediate_dim=32,
    )


def _write_dataset(tmp_path: Path) -> Path:
    vocab = {"</s>": 0, "<pad>": 1, "[UNK]": 2}
    vocab.update({f"w{i}": i + 3 for i in range(VOCAB_SIZE - 3)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    generator = torch.Generator().manual_seed(7)
    samples = []
    for _ in range(6):
        x = torch.randint(3, VOCAB_SIZE, (CONTEXT_LENGTH,), generator=generator)
        y = torch.roll(x, shifts=-1)
        y[-1] = 3
        samples.append((x, y))
    payload = {
        "samples": samples,
        "split": "train",
        "context_length": CONTEXT_LENGTH,
        "vocab_size": VOCAB_SIZE,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "dataset_version": "soren-wp32-fault-injection",
        "manifest_sha256": "soren-wp32-manifest",
        "documents": [{"normalized_content_sha256": "doc-soren-wp32"}],
    }
    data_path = tmp_path / "train.pt"
    torch.save(payload, data_path)
    return data_path


def _train_kwargs(data_path: Path) -> dict:
    return dict(
        data_path=data_path,
        batch_size=2,
        lr=1e-3,
        warmup_steps=0,
        min_lr_ratio=1.0,  # constant LR so split and full runs match exactly
        checkpoint_interval=2,
        seed=123,
        architecture_config=_tiny_config(),
    )


class _MirrorRunner(RecordingRunner):
    """RecordingRunner that copies synced files into a local bucket mirror."""

    def __init__(
        self,
        mirror: Path,
        *,
        returncode: int = 0,
        stderr: str = "",
        partial: bool = False,
    ) -> None:
        super().__init__(returncode=returncode, stderr=stderr)
        self.mirror = mirror
        self.partial = partial

    def run(self, command):
        result = super().run(command)
        if list(command[:3]) == ["hf", "buckets", "sync"]:
            source = Path(command[3])
            self.mirror.mkdir(parents=True, exist_ok=True)
            files = sorted(
                path
                for path in source.rglob("*")
                if path.is_file()
                and path.name != COMPLETED_MARKER
                and not path.name.startswith(".COMPLETED.")
            )
            if self.partial:
                files = files[:1]  # stop mid-upload
            for path in files:
                target = self.mirror / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        return result


# ---------------------------------------------------------------------------
# 1. Interrupted save: truncated shard / missing COMPLETED marker
# ---------------------------------------------------------------------------


def test_interrupted_save_is_refused_by_verify_and_sync(tmp_path: Path) -> None:
    root = tmp_path / "interrupted"
    planned = _shard_checkpoint(root, complete=False)
    (root / ".COMPLETED.interrupted").write_text('{"partial": true}\n', encoding="utf-8")

    ready, problems = verify_checkpoint(root)
    assert not ready
    assert "missing COMPLETED marker" in problems

    runner = RecordingRunner()
    with pytest.raises(CheckpointNotReadyError, match="completion marker"):
        sync_checkpoint(root, DEST_URI, runner=runner, dry_run=False)
    assert runner.calls == []
    assert not (root / COMPLETED_MARKER).exists()

    # A truncated shard cannot be marked complete against the writer's manifest.
    with pytest.raises(CheckpointHubError, match="size mismatch: model-00002-of-00002.safetensors"):
        write_completed_marker(root, planned)
    assert not (root / COMPLETED_MARKER).exists()

    # Repairing the shard allows the marker to be written and verified.
    (root / "model-00002-of-00002.safetensors").write_bytes(b"B" * 128)
    write_completed_marker(root, planned)
    assert verify_checkpoint(root) == (True, [])


def test_stray_partial_shard_blocks_marker_creation(tmp_path: Path) -> None:
    """A leftover partial file must not be certified by an otherwise valid marker."""
    root = tmp_path / "stray-shard"
    _shard_checkpoint(root, complete=True)
    manifest = compute_manifest(root)
    (root / "model-00002-of-00002.safetensors.part").write_bytes(b"partial tail")

    with pytest.raises(CheckpointHubError, match="unexpected file: model-00002-of-00002.safetensors.part"):
        write_completed_marker(root, manifest)
    assert not (root / COMPLETED_MARKER).exists()

    (root / "model-00002-of-00002.safetensors.part").unlink()
    write_completed_marker(root, manifest)
    assert verify_checkpoint(root) == (True, [])


# ---------------------------------------------------------------------------
# 2. Tampered / corrupted shard after COMPLETED
# ---------------------------------------------------------------------------


def test_tampered_shard_after_completed_is_detected(tmp_path: Path) -> None:
    root = tmp_path / "tampered"
    _shard_checkpoint(root, complete=True)
    _publish_ready(root)
    assert verify_checkpoint(root) == (True, [])

    shard_1 = root / "model-00001-of-00002.safetensors"
    shard_2 = root / "model-00002-of-00002.safetensors"
    original_1 = shard_1.read_bytes()
    original_2 = shard_2.read_bytes()

    # Same-size bit flip (content hash changes, size does not).
    shard_2.write_bytes(b"C" * len(original_2))
    ok, problems = verify_checkpoint(root)
    assert not ok
    assert "sha256 mismatch: model-00002-of-00002.safetensors" in problems
    runner = RecordingRunner()
    with pytest.raises(CheckpointNotReadyError, match="completion marker"):
        sync_checkpoint(root, DEST_URI, runner=runner, dry_run=False)
    assert runner.calls == []
    shard_2.write_bytes(original_2)

    # Truncated shard (size mismatch).
    shard_1.write_bytes(original_1[:-16])
    ok, problems = verify_checkpoint(root)
    assert not ok
    assert any(
        problem.startswith("size mismatch: model-00001-of-00002.safetensors")
        for problem in problems
    )
    shard_1.write_bytes(original_1)

    # Unexpected file added after completion.
    (root / "stray.bin").write_bytes(b"junk")
    ok, problems = verify_checkpoint(root)
    assert not ok
    assert "unexpected file: stray.bin" in problems
    (root / "stray.bin").unlink()

    # Tampered COMPLETED marker.
    marker_path = root / COMPLETED_MARKER
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["manifest_sha256"] = "0" * 64
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    ok, problems = verify_checkpoint(root)
    assert not ok
    assert "marker manifest hash does not match the embedded manifest" in problems

    _publish_ready(root)
    assert verify_checkpoint(root) == (True, [])


# ---------------------------------------------------------------------------
# 3. Upload interruption with RecordingRunner
# ---------------------------------------------------------------------------


def test_upload_interruption_never_publishes_a_completed_checkpoint(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    _shard_checkpoint(staged, complete=True)
    manifest = _publish_ready(staged)
    mirror = tmp_path / "hub-mirror"

    interrupted = _MirrorRunner(mirror, returncode=1, stderr="upload interrupted at 42%", partial=True)
    with pytest.raises(CheckpointSyncError, match="upload interrupted at 42%"):
        sync_checkpoint(staged, DEST_URI, runner=interrupted, dry_run=False)
    sync_calls = [call for call in interrupted.calls if "sync" in call]
    assert sync_calls == [["hf", "buckets", "sync", str(staged), DEST_URI]]
    assert not (mirror / COMPLETED_MARKER).exists()
    ok, problems = verify_checkpoint(mirror)
    assert not ok
    assert "missing COMPLETED marker" in problems

    # A partially uploaded mirror is not eligible for another sync or resume.
    with pytest.raises(CheckpointNotReadyError, match="completion marker"):
        sync_checkpoint(mirror, DEST_URI, runner=RecordingRunner(), dry_run=False)

    # Successful retry still leaves the mirror unmarked until Hub-side verification.
    resumed = _MirrorRunner(mirror)
    result = sync_checkpoint(staged, DEST_URI, runner=resumed, dry_run=False)
    assert result["returncode"] == 0
    assert "--delete" not in resumed.calls[0]
    assert not (mirror / COMPLETED_MARKER).exists()
    assert verify_checkpoint(mirror) == (False, ["missing COMPLETED marker"])

    # Transfer corruption is refused by write_completed_marker against source manifest.
    mirror_shard = mirror / "model-00002-of-00002.safetensors"
    mirror_shard.write_bytes(b"C" * 128)
    with pytest.raises(CheckpointHubError, match="sha256 mismatch: model-00002-of-00002.safetensors"):
        write_completed_marker(mirror, manifest)
    assert not (mirror / COMPLETED_MARKER).exists()

    # Only after a clean Hub-side re-hash is the published COMPLETED marker written.
    mirror_shard.write_bytes(b"B" * 128)
    write_completed_marker(mirror, manifest)
    assert verify_checkpoint(mirror) == (True, [])


# ---------------------------------------------------------------------------
# 4. Last-known-good recovery with deterministic loss
# ---------------------------------------------------------------------------


def test_last_known_good_recovery_reproduces_deterministic_loss(tmp_path: Path) -> None:
    data_path = _write_dataset(tmp_path)
    kwargs = _train_kwargs(data_path)

    full_ckpt, full_model, full_losses = train(output_dir=tmp_path / "full", steps=4, **kwargs)
    part1_ckpt, _, part1_losses = train(output_dir=tmp_path / "part1", steps=2, **kwargs)
    assert part1_losses == pytest.approx(full_losses[:2], rel=1e-6, abs=1e-8)
    assert part1_ckpt.name == "checkpoint_final.pt"

    # Publish both checkpoints as verified hub directories.
    hub_2 = tmp_path / "hub" / "step-2"
    hub_4 = tmp_path / "hub" / "step-4"
    hub_2.mkdir(parents=True)
    hub_4.mkdir(parents=True)
    shutil.copyfile(tmp_path / "part1" / "checkpoint_step_2.pt", hub_2 / "checkpoint.pt")
    shutil.copyfile(full_ckpt, hub_4 / "checkpoint.pt")
    _publish_ready(hub_2)
    _publish_ready(hub_4)
    assert verify_checkpoint(hub_2) == (True, [])
    assert verify_checkpoint(hub_4) == (True, [])

    # Corrupt the newest checkpoint in place (same size, flipped byte).
    newest = hub_4 / "checkpoint.pt"
    raw = bytearray(newest.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    newest.write_bytes(raw)
    ok, problems = verify_checkpoint(hub_4)
    assert not ok
    assert "sha256 mismatch: checkpoint.pt" in problems

    # The previous known-good checkpoint is intact; the newest is not loadable.
    assert verify_checkpoint(hub_2) == (True, [])
    with pytest.raises(DistributedError, match="COMPLETED"):
        load_distributed_checkpoint(hub_4)

    resume_kwargs = {key: value for key, value in kwargs.items() if key != "architecture_config"}
    recovered_ckpt, recovered_model, recovered_losses = train(
        output_dir=tmp_path / "recovered",
        steps=2,
        resume_from=hub_2 / "checkpoint.pt",
        **resume_kwargs,
    )
    assert recovered_losses == pytest.approx(full_losses, rel=1e-6, abs=1e-8)
    for name, tensor in full_model.state_dict().items():
        assert torch.allclose(recovered_model.state_dict()[name], tensor, atol=1e-6, rtol=1e-5)
    state = torch.load(recovered_ckpt, weights_only=False, map_location="cpu")
    assert state["step"] == 4
    assert state["parent_checkpoint"] == str(hub_2 / "checkpoint.pt")


# ---------------------------------------------------------------------------
# 5. Data-loading fault before resume
# ---------------------------------------------------------------------------


def test_data_loading_fault_rejects_before_resume(tmp_path: Path) -> None:
    data_path = _write_dataset(tmp_path)
    kwargs = _train_kwargs(data_path)
    resume_ckpt, _, _ = train(output_dir=tmp_path / "part1", steps=2, **kwargs)
    resume_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in ("architecture_config", "data_path")
    }

    missing = tmp_path / "dataset_gone.pt"
    out_missing = tmp_path / "out_missing"
    with pytest.raises(FileNotFoundError, match="dataset_gone.pt"):
        train(resume_from=resume_ckpt, data_path=missing, output_dir=out_missing, steps=2, **resume_kwargs)
    assert not out_missing.exists()

    corrupt = tmp_path / "dataset_corrupt.pt"
    corrupt.write_bytes(b"NOT_A_WEIGHTS_ONLY_TORCH_DATASET")
    out_corrupt = tmp_path / "out_corrupt"
    with pytest.raises(ValueError, match="dataset_corrupt.pt") as error:
        train(resume_from=resume_ckpt, data_path=corrupt, output_dir=out_corrupt, steps=2, **resume_kwargs)
    assert "weights-only PyTorch dataset" in str(error.value)
    assert not out_corrupt.exists()

    invalid_payload = torch.load(data_path, weights_only=True, map_location="cpu")
    invalid_payload["samples"] = [(torch.tensor([VOCAB_SIZE + 5]), torch.tensor([3]))]
    invalid = tmp_path / "dataset_invalid.pt"
    torch.save(invalid_payload, invalid)
    out_invalid = tmp_path / "out_invalid"
    with pytest.raises(ValueError, match="dataset_invalid.pt") as error:
        train(resume_from=resume_ckpt, data_path=invalid, output_dir=out_invalid, steps=2, **resume_kwargs)
    assert "outside the vocabulary" in str(error.value)
    assert not out_invalid.exists()


# ---------------------------------------------------------------------------
# 6. Distributed topology mismatch on resume
# ---------------------------------------------------------------------------


def test_distributed_topology_mismatch_on_resume_is_refused(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "dist-checkpoint"
    state = {
        "model_state_dict": {"tok_embed.weight": torch.arange(6, dtype=torch.float32)},
        "optimizer_state_dict": {"state": {}, "param_groups": []},
        "config": {"architecture": "legacy"},
        "step": 2,
        "losses": [1.0, 0.5],
    }
    save_distributed_checkpoint(
        checkpoint_dir, state, rank=0, world_size=2, backend="gloo"
    )
    assert verify_checkpoint(checkpoint_dir) == (True, [])

    with pytest.raises(TopologyMismatchError, match="world_size mismatch"):
        load_distributed_checkpoint(checkpoint_dir, world_size=4, backend="gloo")
    with pytest.raises(TopologyMismatchError, match="backend mismatch"):
        load_distributed_checkpoint(checkpoint_dir, world_size=2, backend="nccl")

    matching = load_distributed_checkpoint(checkpoint_dir, world_size=2, backend="gloo")
    assert matching["step"] == 2
    overridden = load_distributed_checkpoint(
        checkpoint_dir, world_size=4, backend="nccl", allow_topology_mismatch=True
    )
    assert overridden["distributed_topology"]["world_size"] == 2

    # A corrupted topology checkpoint is refused before any state is returned.
    target = checkpoint_dir / "checkpoint.pt"
    raw = bytearray(target.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    target.write_bytes(raw)
    ok, problems = verify_checkpoint(checkpoint_dir)
    assert not ok
    assert "sha256 mismatch: checkpoint.pt" in problems
    with pytest.raises(DistributedError, match="COMPLETED"):
        load_distributed_checkpoint(checkpoint_dir, world_size=2, backend="gloo")
