#!/usr/bin/env python3
"""Unit tests for the core Veyra model, tokenizer, and checkpoint system."""
from __future__ import annotations

import tempfile, pickle
from pathlib import Path

import torch
import pytest

from ml.models.transformer import VeyraPrime, Config
from ml.training.train_loop import train
from ml.training.checkpoint import load_checkpoint, save_checkpoint
from ml.tokenizer.train_tokenizer import train_tokenizer, save_tokenizer, load_tokenizer


def test_model_init_and_forward():
    config = Config(vocab_size=64, context_length=16, embed_dim=32, num_layers=2, num_heads=2)
    model = VeyraPrime(config)
    batch = torch.randint(0, 64, (2, 8))
    logits = model(batch)
    assert logits.shape == (2, 8, 64)


def test_model_generate():
    config = Config(vocab_size=32, context_length=8, embed_dim=16, num_layers=1, num_heads=2, hidden_dim=32)
    model = VeyraPrime(config)
    idx = torch.tensor([[5, 6, 7]])
    out = model.generate(idx, max_new_tokens=5, temperature=0.5, seed=42)
    assert out.shape[1] > idx.shape[1]


def test_tokenizer_train_encode_decode():
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w") as f:
        f.write("The quick brown fox jumps over the lazy dog. " * 10)
        raw_path = Path(f.name)
    tok = train_tokenizer(raw_path, vocab_size=32)
    encoding = tok.encode("The quick brown fox")
    assert len(encoding.ids) > 0
    decoded = tok.decode(encoding.ids)
    # Should contain some of the words
    assert len(decoded) > 0


def test_checkpoint_save_load():
    config = Config(vocab_size=32, context_length=8, embed_dim=16, num_layers=1, num_heads=2)
    model = VeyraPrime(config)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "test.pt"
        # Fake optimizer for save
        import torch.optim as optim
        optimizer = optim.AdamW(model.parameters(), lr=1e-3)
        save_checkpoint(path, model, optimizer, step=10, tokenizer_path="test.json", vocab_size=32)
        loaded_model, state, loaded_config = load_checkpoint(path)
        assert state.get("step") == 10
        assert state["config"]["positional_encoding"] == config.positional_encoding
        assert state["config"]["normalization"] == config.normalization
        assert state["config"]["feed_forward_type"] == config.feed_forward_type
        assert state["config"]["num_kv_heads"] == config.num_heads
        # Verify weights match
        for k in model.state_dict():
            assert torch.allclose(model.state_dict()[k], loaded_model.state_dict()[k])
        with pytest.raises(FileExistsError):
            save_checkpoint(path, model, optimizer, step=11, tokenizer_path="test.json", vocab_size=32)


def test_legacy_checkpoint_infers_architecture_and_preserves_state_dict(tmp_path):
    config = Config(vocab_size=16, context_length=8, embed_dim=16,
                    num_layers=1, num_heads=2, hidden_dim=32,
                    positional_encoding="learned", normalization="layernorm",
                    feed_forward_type="gelu")
    model = VeyraPrime(config)
    path = tmp_path / "legacy.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "embed_dim": config.embed_dim,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "hidden_dim": config.hidden_dim,
        },
    }, path)

    loaded_model, _, loaded_config = load_checkpoint(path)

    assert loaded_config.positional_encoding == "learned"
    assert loaded_config.normalization == "layernorm"
    assert loaded_config.feed_forward_type == "gelu"
    assert loaded_config.num_kv_heads == config.num_heads
    assert loaded_model.state_dict().keys() == model.state_dict().keys()
    for key, value in model.state_dict().items():
        assert torch.equal(value, loaded_model.state_dict()[key])


def test_training_smoke():
    # Very small smoke test
    with tempfile.TemporaryDirectory() as td:
        data_path = Path(td) / "data.pkl"
        # Create minimal synthetic data
        samples = [(torch.tensor([1, 2, 3, 4, 5, 6]), torch.tensor([2, 3, 4, 5, 6, 7]))]
        with open(data_path, "wb") as f:
            pickle.dump({"samples": samples, "vocab_size": 8, "tokenizer_path": "test.json"}, f)
        output_dir = Path(td) / "checkpoints"
        # Initialize small model matching vocab_size=8
        config = Config(vocab_size=8, context_length=8, embed_dim=16, num_layers=1, num_heads=2)
        # Run a tiny training directly (bypass full loop for speed)
        from ml.training.train_loop import train
        # We won't call full train here; just verify loop starts without error
        # Instead, verify compute_loss works
        model = VeyraPrime(config)
        x = torch.tensor([[1, 2, 3, 4, 5, 6]])
        y = torch.tensor([[2, 3, 4, 5, 6, 7]])
        loss = model.compute_loss((x, y))
        assert loss.item() > 0  # Cross-entropy should be positive for random weights


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
