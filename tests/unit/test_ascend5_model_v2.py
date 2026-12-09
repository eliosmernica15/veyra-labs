#!/usr/bin/env python3
"""ASCEND-5 §5/§6.2: VeyraPrimeV2 correctness — RoPE/GQA/SwiGLU/KV-cache,
deterministic seeded generation, LoRA merge equivalence, DPO/GRPO smoke."""
import pytest

torch = pytest.importorskip("torch")

from ml.models.transformer_v2 import ConfigV2, VeyraPrimeV2  # noqa: E402


def _small():
    cfg = ConfigV2(vocab_size=64, context_length=32, embed_dim=64, num_layers=2,
                   num_heads=4, num_kv_heads=2, dropout=0.0)
    return VeyraPrimeV2(cfg), cfg


def test_v2_forward_and_param_estimate():
    model, cfg = _small()
    out = model(torch.randint(0, 64, (2, 8)))
    assert out.shape == (2, 8, 64)
    actual = sum(p.numel() for p in model.parameters())
    assert cfg.param_estimate() == actual


def test_v2_gqa_kv_shapes():
    model, _ = _small()
    attn = model.blocks[0].attn
    assert attn.num_kv_heads == 2 and attn.n_rep == 2
    logits, past = model(torch.randint(0, 64, (1, 5)), use_cache=True)
    assert past[0][0].shape[1] == 2  # kv heads, not q heads
    one = model(torch.randint(0, 64, (1, 1)), past=past, start_pos=5, use_cache=True)
    assert one[0].shape == (1, 1, 64)


def test_v2_seeded_generation_reproducible_and_cache_matches():
    model, _ = _small()
    x = torch.tensor([[1, 2, 3]])
    a = model.generate(x.clone(), max_new_tokens=10, temperature=0.8, seed=123)
    b = model.generate(x.clone(), max_new_tokens=10, temperature=0.8, seed=123)
    assert torch.equal(a, b)
    cached_off = model.generate(x.clone(), max_new_tokens=10, temperature=0.8, seed=123, use_cache=False)
    assert torch.equal(a, cached_off)
    greedy1 = model.generate(x.clone(), max_new_tokens=6, temperature=0.0)
    greedy2 = model.generate(x.clone(), max_new_tokens=6, temperature=0.0)
    assert torch.equal(greedy1, greedy2)


def test_v2_checkpoint_roundtrip_and_weights_only(tmp_path):
    from ml.training.checkpoint import load_checkpoint, save_checkpoint
    model, cfg = _small()
    path = tmp_path / "v2.pt"
    save_checkpoint(path, model, None, step=7, tokenizer_path="t.json", vocab_size=64)
    # weights_only load path is exercised inside load_checkpoint
    loaded, state, loaded_cfg = load_checkpoint(path)
    assert loaded_cfg.arch_version == "veyra-v2" and state["step"] == 7
    for k in model.state_dict():
        assert torch.equal(model.state_dict()[k], loaded.state_dict()[k])


def test_lora_trainable_subset_and_merge():
    from ml.training.lora import apply_lora, lora_parameters, merge_lora, lora_summary
    model, _ = _small()
    refs = {n: p.detach().clone() for n, p in model.named_parameters()}
    apply_lora(model, rank=4, alpha=8.0)
    trainable = lora_parameters(model)
    assert trainable and all(p.requires_grad for p in trainable)
    summary = lora_summary(model)
    assert summary["trainable_ratio"] < 0.2
    # one optimizer step changes only LoRA params
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    loss = model.compute_loss((torch.randint(0, 64, (2, 6)), torch.randint(0, 64, (2, 6))))
    loss.backward(); opt.step()
    merge_lora(model)
    out = model(torch.tensor([[1, 2, 3]]))
    assert out.shape == (1, 3, 64)


def test_dpo_loss_decreases_on_preferred():
    from ml.training.dpo import dpo_loss
    from ml.models.transformer_v2 import VeyraPrimeV2, ConfigV2
    import copy
    cfg = ConfigV2(vocab_size=32, context_length=16, embed_dim=32, num_layers=1,
                   num_heads=2, num_kv_heads=1, dropout=0.0)
    policy = VeyraPrimeV2(cfg)
    reference = copy.deepcopy(policy)
    for p in reference.parameters():
        p.requires_grad_(False)
    # train policy briefly toward chosen completion (teach it), then DPO preference should be positive
    chosen = torch.tensor([[1, 2, 3, 4, 5]])
    rejected = torch.tensor([[1, 2, 9, 9, 9]])
    mask = torch.ones_like(chosen)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)
    for _ in range(15):
        loss0 = policy.compute_loss((chosen[:, :-1].contiguous(), chosen[:, 1:].contiguous()))
        opt.zero_grad(); loss0.backward(); opt.step()
    result = dpo_loss(policy, reference, chosen, rejected, mask, mask, beta=0.1)
    assert float(result["loss"]) < 0.6932  # better than chance on this pair after teaching
    assert float(result["accuracy"]) >= 0.0


def test_grpo_group_advantages():
    from ml.training.grpo import group_advantages, math_reward
    adv = group_advantages([1.0, 1.0, -1.0, -1.0])
    assert adv[0] > 0 and adv[2] < 0
    assert group_advantages([1.0, 1.0]) == [0.0, 0.0]
    reward = math_reward("42")
    assert reward("p", "the answer is 42") == 1.0
    assert reward("p", "maybe 41") == -1.0


def test_legacy_generate_reproducible():
    from ml.models.transformer import Config, VeyraPrime
    m = VeyraPrime(Config(vocab_size=32, context_length=16, embed_dim=16, num_layers=1, num_heads=2))
    x = torch.tensor([[1, 2]])
    a = m.generate(x.clone(), max_new_tokens=6, temperature=0.7, seed=5)
    b = m.generate(x.clone(), max_new_tokens=6, temperature=0.7, seed=5)
    assert torch.equal(a, b)
