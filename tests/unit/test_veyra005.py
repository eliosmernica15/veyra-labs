#!/usr/bin/env python3
"""Rigorous mathematical and behavioral tests for Veyra-005 / Veyra-006 architectures."""
from __future__ import annotations

from pathlib import Path
import torch

from ml.models.loader import load_any_checkpoint, save_safetensors_checkpoint
from ml.models.scaling import PRESET_CONFIGS, benchmark_model_throughput, estimate_memory_profile
from ml.models.veyra005 import (
    RMSNorm,
    RotaryEmbedding,
    Veyra005Config,
    Veyra005ForCausalLM,
    apply_rotary_pos_emb,
)


def test_exact_parameter_estimator_matches_dense_and_untied_and_moe():
    for name, cfg in PRESET_CONFIGS.items():
        # Small models instantiated directly to verify exact parameter math
        if cfg.param_estimate() < 30_000_000:
            model = Veyra005ForCausalLM(cfg)
            assert model.num_parameters() == cfg.param_estimate(), f"Mismatch on {name}"

    untied_cfg = Veyra005Config(
        vocab_size=128, context_length=32, embed_dim=64, num_layers=2,
        num_heads=4, num_kv_heads=2, intermediate_dim=128, tie_word_embeddings=False,
    )
    untied_model = Veyra005ForCausalLM(untied_cfg)
    assert untied_model.num_parameters() == untied_cfg.param_estimate()
    assert untied_model.lm_head.weight.data_ptr() != untied_model.tok_embed.weight.data_ptr()


def test_rmsnorm_unit_rms_and_dtype_preservation():
    norm = RMSNorm(dim=64, eps=1e-6)
    x = torch.randn(2, 16, 64, dtype=torch.bfloat16) * 5.0
    y = norm(x)
    assert y.dtype == torch.bfloat16
    rms = y.float().pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=2e-2)


def test_rope_relative_position_invariance_and_norm_preservation():
    rope = RotaryEmbedding(head_dim=32, max_position_embeddings=128)
    q_vec = torch.randn(1, 2, 1, 32)
    k_vec = torch.randn(1, 2, 1, 32)

    #Norm preservation under orthogonal 2D rotation
    cos_0, sin_0 = rope(10, q_vec.device, position_ids=torch.tensor([[7]]))
    q_rot, k_rot = apply_rotary_pos_emb(q_vec, k_vec, cos_0, sin_0)
    assert torch.allclose(q_vec.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_vec.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5)

    # Relative shift invariance: <R(m)q, R(n)k> == <R(m+delta)q, R(n+delta)k>
    m, n, delta = 3, 9, 15
    cos_m, sin_m = rope(64, q_vec.device, position_ids=torch.tensor([[m]]))
    cos_n, sin_n = rope(64, q_vec.device, position_ids=torch.tensor([[n]]))
    qm, _ = apply_rotary_pos_emb(q_vec, k_vec, cos_m, sin_m)
    _, kn = apply_rotary_pos_emb(q_vec, k_vec, cos_n, sin_n)
    dot_base = (qm * kn).sum(dim=-1)

    cos_md, sin_md = rope(64, q_vec.device, position_ids=torch.tensor([[m + delta]]))
    cos_nd, sin_nd = rope(64, q_vec.device, position_ids=torch.tensor([[n + delta]]))
    qmd, _ = apply_rotary_pos_emb(q_vec, k_vec, cos_md, sin_md)
    _, knd = apply_rotary_pos_emb(q_vec, k_vec, cos_nd, sin_nd)
    dot_shifted = (qmd * knd).sum(dim=-1)

    assert torch.allclose(dot_base, dot_shifted, atol=1e-5)


def test_causal_masking_prevents_future_token_leakage():
    cfg = Veyra005Config(vocab_size=64, context_length=32, embed_dim=64, num_layers=2, num_heads=4, num_kv_heads=2, intermediate_dim=128)
    model = Veyra005ForCausalLM(cfg).eval()

    seq_a = torch.tensor([[1, 5, 9, 12, 20, 31, 4, 8]])
    seq_b = torch.tensor([[1, 5, 9, 12, 55, 60, 61, 62]])  # Diverges at index 4
    with torch.no_grad():
        logits_a = model(seq_a)
        logits_b = model(seq_b)

    # Positions 0..3 MUST be strictly unaffected by tokens at positions 4..7
    assert torch.allclose(logits_a[:, :4, :], logits_b[:, :4, :], atol=1e-5)
    assert not torch.allclose(logits_a[:, 4:, :], logits_b[:, 4:, :], atol=1e-5)


def test_kv_cache_prefill_and_decode_matches_uncached_exactly():
    cfg = Veyra005Config(vocab_size=128, context_length=64, embed_dim=64, num_layers=3, num_heads=4, num_kv_heads=2, intermediate_dim=160)
    model = Veyra005ForCausalLM(cfg).eval()
    prompt = torch.tensor([[4, 19, 27, 33, 8, 12], [9, 2, 41, 15, 7, 30]])

    # Greedy deterministic generation: cached vs uncached MUST produce identical token sequences
    out_cached = model.generate(prompt, max_new_tokens=15, temperature=0.0, do_sample=False, use_cache=True)
    out_uncached = model.generate(prompt, max_new_tokens=15, temperature=0.0, do_sample=False, use_cache=False)
    assert torch.equal(out_cached, out_uncached)

    # Also verify exact logit numerical agreement step-by-step
    with torch.no_grad():
        full_logits = model(out_cached)
        prefill = model(prompt, use_cache=True, return_dict=True)
        cache = prefill["kv_cache"]
        assert torch.allclose(prefill["logits"], full_logits[:, :prompt.shape[1], :], atol=1e-5)
        step_logits = []
        for pos in range(prompt.shape[1], out_cached.shape[1]):
            res = model(out_cached[:, pos:pos + 1], kv_cache=cache, use_cache=True, return_dict=True)
            step_logits.append(res["logits"])
        Incremental = torch.cat(step_logits, dim=1)
        assert torch.allclose(Incremental, full_logits[:, prompt.shape[1]:, :], atol=1e-4)


def test_sampling_penalties_eos_and_stop_sequences():
    cfg = Veyra005Config(vocab_size=64, context_length=32, embed_dim=32, num_layers=2, num_heads=4, num_kv_heads=2, intermediate_dim=64)
    model = Veyra005ForCausalLM(cfg).eval()
    prompt = torch.tensor([[2, 3, 4]])
    out = model.generate(
        prompt,
        max_new_tokens=12,
        temperature=0.8,
        top_k=10,
        top_p=0.9,
        repetition_penalty=1.2,
        frequency_penalty=0.3,
        presence_penalty=0.2,
        seed=123,
        eos_token_id=0,
        pad_token_id=1,
        stop_sequences=[[9, 10]],
    )
    assert out.shape[0] == 1
    assert 3 < out.shape[1] <= 15


def test_moe_architecture_forward_backward_and_safetensors_roundtrip(tmp_path: Path):
    moe_cfg = Veyra005Config(
        architecture_version="veyra-006-moe",
        vocab_size=96,
        context_length=32,
        embed_dim=48,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=96,
        num_experts=4,
        num_experts_per_tok=2,
        gradient_checkpointing=True,
    )
    model = Veyra005ForCausalLM(moe_cfg)
    x = torch.randint(0, 96, (2, 16))
    y = torch.randint(0, 96, (2, 16))
    loss = model.compute_loss((x, y))
    loss.backward()
    assert loss.item() > 0
    assert model.get_moe_aux_loss().item() > 0

    # Safetensors save + load round-trip
    ckpt_dir = tmp_path / "veyra006_ckpt"
    save_safetensors_checkpoint(
        ckpt_dir,
        model,
        metadata={"architecture_version": "veyra-006-moe", "config": moe_cfg.to_dict(), "step": 3},
    )
    loaded_model, meta, loaded_cfg = load_any_checkpoint(ckpt_dir, device="cpu")
    assert isinstance(loaded_model, Veyra005ForCausalLM)
    assert loaded_cfg.num_experts == 4
    model.eval()
    loaded_model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), loaded_model(x), atol=1e-6)


def test_scaling_estimator_and_throughput_benchmark():
    cfg = Veyra005Config(vocab_size=256, context_length=64, embed_dim=64, num_layers=2, num_heads=4, num_kv_heads=2, intermediate_dim=128)
    mem = estimate_memory_profile(cfg, batch_size=2, seq_len=64)
    assert mem.total_training_bytes > mem.model_weights_bytes
    bench = benchmark_model_throughput(cfg, batch_size=2, seq_len=32, gen_tokens=8, steps=2)
    assert bench["estimator_exact_match"] is True
    assert bench["train_tokens_per_sec"] > 0
    assert bench["inference_cached_tokens_per_sec"] > 0


def test_backward_compatible_loader_loads_preserved_veyra000_baseline():
    baseline = Path("checkpoints/checkpoint_final.pt")
    model, state, cfg = load_any_checkpoint(baseline, device="cpu", verify_tokenizer_path=Path("datasets/processed/tokenizer.json"))
    assert state["step"] == 35
    assert cfg.vocab_size == 155
    x = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, 4, 155)
