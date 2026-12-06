from __future__ import annotations

import pytest
import torch

from ml.models.transformer import Config, VeyraPrime


def _small_config(**overrides) -> Config:
    values = {
        "vocab_size": 32,
        "context_length": 12,
        "embed_dim": 16,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "hidden_dim": 24,
        "dropout": 0.0,
    }
    values.update(overrides)
    return Config(**values)


def test_rope_gqa_model_has_exact_parameter_count_and_tied_embeddings():
    model = VeyraPrime(_small_config())

    assert model.config.positional_encoding == "rope"
    assert model.config.num_kv_heads == 2
    assert model.param_estimate_ == sum(parameter.numel() for parameter in model.parameters())
    assert model.param_estimate_ == model.config.param_estimate()
    assert model.tok_embed.weight is model.lm_head.weight


def test_cached_attention_matches_full_sequence_logits():
    model = VeyraPrime(_small_config()).eval()
    tokens = torch.tensor([[2, 4, 6, 8, 10, 12]])
    with torch.no_grad():
        full_logits = model(tokens)
        prefix_logits, cache = model(tokens[:, :4], use_cache=True)
        cached_logits, cache = model(tokens[:, 4:5], cache, use_cache=True)
        cached_last_logits, _ = model(tokens[:, 5:], cache, use_cache=True)

    assert torch.allclose(prefix_logits, full_logits[:, :4], atol=1e-6, rtol=1e-5)
    assert torch.allclose(cached_logits, full_logits[:, 4:5], atol=1e-6, rtol=1e-5)
    assert torch.allclose(cached_last_logits, full_logits[:, 5:], atol=1e-6, rtol=1e-5)


def test_legacy_architecture_retains_checkpoint_parameter_layout():
    config = _small_config(
        num_kv_heads=4,
        positional_encoding="learned",
        normalization="layernorm",
        feed_forward_type="gelu",
        architecture_version="veyra-prime-0.1",
    )
    model = VeyraPrime(config)

    assert "pos_embed.weight" in model.state_dict()
    assert "blocks.0.ffn.net.0.weight" in model.state_dict()
    assert "blocks.0.ln1.bias" in model.state_dict()
    assert model.param_estimate_ == config.param_estimate()
    assert model(torch.tensor([[1, 2, 3]])).shape == (1, 3, 32)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_kv_heads": 3}, "divisor"),
        ({"dropout": 1.0}, "dropout"),
        ({"embed_dim": 15, "num_heads": 3, "num_kv_heads": 3}, "even attention head dimension"),
        ({"positional_encoding": "unknown"}, "positional_encoding"),
    ],
)
def test_invalid_architecture_config_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _small_config(**kwargs)


def test_generation_validates_sampling_parameters():
    model = VeyraPrime(_small_config())
    prompt = torch.tensor([[1, 2]])

    with pytest.raises(ValueError, match="top_p"):
        model.generate(prompt, top_p=0)
    with pytest.raises(ValueError, match="repetition_penalty"):
        model.generate(prompt, repetition_penalty=0.5)


@pytest.mark.parametrize(
    ("prompt_length", "max_new_tokens"),
    [(13, 1), (10, 3)],
)
def test_generation_rejects_context_overflow(prompt_length, max_new_tokens):
    model = VeyraPrime(_small_config())
    prompt = torch.arange(1, prompt_length + 1).reshape(1, -1)

    with pytest.raises(ValueError, match="context length"):
        model.generate(prompt, max_new_tokens=max_new_tokens)


def test_streaming_generation_matches_complete_generation_within_context():
    model = VeyraPrime(_small_config()).eval()
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])

    complete = model.generate(prompt, max_new_tokens=3, seed=7, top_k=4)
    streamed = list(model.generate_stream(prompt, max_new_tokens=3, seed=7, top_k=4))

    assert len(streamed) == 3
    assert complete.shape == (1, prompt.shape[1] + 3)
    assert torch.equal(complete[:, prompt.shape[1]:], torch.cat(streamed, dim=1))
    assert torch.equal(complete[:, :prompt.shape[1]], prompt)
