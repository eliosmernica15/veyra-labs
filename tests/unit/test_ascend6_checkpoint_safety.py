"""CLI and comparison helpers must not unpickle checkpoint objects."""
import argparse
from pathlib import Path

import pytest
import torch

from apps.cli.veyra import inspect_model
from ml.comparison.model_compare import compare_checkpoints
from ml.models.transformer_v2 import ConfigV2, VeyraPrimeV2
from ml.training.checkpoint import save_checkpoint


def _write_marker(path):
    Path(path).write_text("arbitrary code executed")


class _UnsafePayload:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return _write_marker, (self.marker,)


def test_cli_inspects_v2_checkpoint_and_comparison_keeps_metadata(tmp_path, capsys):
    cfg = ConfigV2(vocab_size=16, context_length=8, embed_dim=16, num_layers=1,
                   num_heads=2, num_kv_heads=1, hidden_dim=32)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, VeyraPrimeV2(cfg), None, 3, "tokenizer.json", 16)
    inspect_model(argparse.Namespace(checkpoint=checkpoint))
    output = capsys.readouterr().out
    assert "Architecture: veyra-v2" in output and "Checkpoint step: 3" in output
    result = compare_checkpoints(checkpoint, checkpoint, ["sample"])
    assert result["a"]["step"] == 3 and result["b"]["vocab"] == 16


def test_unsafe_pickle_is_rejected_by_cli_and_comparison(tmp_path, capsys):
    checkpoint, marker = tmp_path / "unsafe.pt", tmp_path / "executed"
    torch.save({"model_state_dict": {}, "extra": _UnsafePayload(marker)}, checkpoint)
    inspect_model(argparse.Namespace(checkpoint=checkpoint))
    assert "ERROR inspecting checkpoint" in capsys.readouterr().out
    assert not marker.exists()
    with pytest.raises(Exception):
        compare_checkpoints(checkpoint, checkpoint, [])
    assert not marker.exists()
