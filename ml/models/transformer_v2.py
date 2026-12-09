#!/usr/bin/env python3
"""VeyraPrimeV2 — modern decoder-only Transformer (ASCEND-5 §5/§6.2).

Fixes the defects recorded in ARCHITECTURE_AUDIT for the legacy model:
- RoPE is actually applied in attention (legacy class was dead code),
- RMSNorm (no mean-centering, no bias params),
- SwiGLU feed-forward,
- Grouped-Query Attention (``num_kv_heads`` < ``num_heads``),
- ``F.scaled_dot_product_attention`` (flash/mem-efficient kernels where
  available) instead of hand-rolled masked softmax,
- KV caching for generation (legacy recomputed the full prefix per token),
- deterministic generation via an explicit ``torch.Generator`` (the legacy
  path reseeded the *global* RNG), greedy decoding at temperature 0,
  repetition penalty and min-p filtering.

Versioned: ``ConfigV2.arch_version == "veyra-v2"`` is stored in every
checkpoint and dispatched by ``ml/training/checkpoint.load_checkpoint``.
Legacy checkpoints keep loading through the original ``VeyraPrime`` class,
whose parameter names are untouched.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConfigV2:
    def __init__(
        self,
        vocab_size: int = 4096,
        context_length: int = 512,
        embed_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        tie_weights: bool = True,
        arch_version: str = "veyra-v2",
        device: str = "cpu",
    ):
        assert embed_dim % num_heads == 0, "embed_dim must divide by num_heads"
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        assert num_heads % self.num_kv_heads == 0, "num_heads must divide by num_kv_heads (GQA)"
        self.head_dim = embed_dim // num_heads
        # SwiGLU hidden sizing convention: ~2/3 * 4 * embed, rounded to multiple of 8
        if hidden_dim is None:
            hidden_dim = int(2 * (4 * embed_dim) / 3)
            hidden_dim = max(8, (hidden_dim // 8) * 8)
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.rope_base = rope_base
        self.qk_norm = qk_norm
        self.tie_weights = tie_weights
        self.arch_version = arch_version
        self.device = torch.device(device)

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in (
            "vocab_size", "context_length", "embed_dim", "num_layers", "num_heads",
            "num_kv_heads", "hidden_dim", "dropout", "rope_base", "qk_norm",
            "tie_weights", "arch_version")}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConfigV2":
        allowed = {k: data[k] for k in cls().to_dict() if k in data}
        return cls(**allowed)

    def param_estimate(self) -> int:
        emb = self.vocab_size * self.embed_dim
        per_layer = (self.embed_dim * self.head_dim * (self.num_heads + 2 * self.num_kv_heads)  # qkv
                     + self.embed_dim * self.embed_dim  # o
                     + 3 * self.embed_dim * self.hidden_dim  # SwiGLU w1,w2,w3
                     + 2 * self.embed_dim + (2 * self.head_dim if self.qk_norm else 0))  # RMSNorm weights
        head = 0 if self.tie_weights else emb
        return emb + self.num_layers * per_layer + self.embed_dim + head


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight).to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (..., T, head_dim); cos/sin: (T, head_dim/2) broadcastable."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([-x2, x1], dim=-1).flatten(-2, -1)
    repeated_cos = cos.repeat_interleave(2, dim=-1)[..., : x.shape[-1]]
    repeated_sin = sin.repeat_interleave(2, dim=-1)[..., : x.shape[-1]]
    return x * repeated_cos + rotated * repeated_sin


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 8192, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs), persistent=False)
        self.max_len = max_len

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        seq = x.shape[-2]
        end = start_pos + seq
        if end > self.cos_cached.shape[0]:
            # extend cache on the fly (longer than configured max_len)
            t = torch.arange(end, device=x.device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.float())
            cos, sin = torch.cos(freqs), torch.sin(freqs)
        else:
            cos, sin = self.cos_cached[start_pos:end], self.sin_cached[start_pos:end]
        return apply_rope(x, cos.to(x.device), sin.to(x.device))


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ConfigV2):
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(config.embed_dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if config.qk_norm else nn.Identity()
        self.rope = RotaryEmbedding(self.head_dim, max_len=max(1024, config.context_length), base=config.rope_base)
        self.attn_dropout = config.dropout

    def forward(self, x: torch.Tensor, past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                start_pos: int = 0, use_cache: bool = False):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q = self.rope(q, start_pos)
        k = self.rope(k, start_pos)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        new_past = (k, v) if use_cache else None
        if self.n_rep > 1:  # expand KV heads for GQA (SDPA also has enable_gqa, kept explicit for compat)
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        # Causal mask only needed when attending over >1 new position.
        is_causal = past is None and T > 1
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal,
                                             dropout_p=self.attn_dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out), new_past


class SwiGLU(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class BlockV2(nn.Module):
    def __init__(self, config: ConfigV2):
        super().__init__()
        self.attn_norm = RMSNorm(config.embed_dim)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.embed_dim)
        self.ffn = SwiGLU(config.embed_dim, config.hidden_dim, config.dropout)

    def forward(self, x, past=None, start_pos=0, use_cache=False):
        attn_out, new_past = self.attn(self.attn_norm(x), past=past, start_pos=start_pos, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_past


class VeyraPrimeV2(nn.Module):
    """Versioned modern architecture. See module docstring."""

    def __init__(self, config: Optional[ConfigV2] = None):
        super().__init__()
        self.config = config or ConfigV2()
        c = self.config
        self.tok_embed = nn.Embedding(c.vocab_size, c.embed_dim)
        self.embed_dropout = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([BlockV2(c) for _ in range(c.num_layers)])
        self.final_norm = RMSNorm(c.embed_dim)
        self.lm_head = nn.Linear(c.embed_dim, c.vocab_size, bias=False)
        if c.tie_weights:
            self.lm_head.weight = self.tok_embed.weight
        self.apply(self._init_weights)
        if c.tie_weights:
            self.lm_head.weight = self.tok_embed.weight
        self.param_estimate_ = c.param_estimate()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, past: Optional[list] = None, start_pos: int = 0,
                use_cache: bool = False):
        if past is None and idx.shape[1] > self.config.context_length and start_pos == 0:
            raise ValueError(f"sequence length {idx.shape[1]} exceeds context_length {self.config.context_length}")
        x = self.embed_dropout(self.tok_embed(idx))
        new_past = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            block_past = past[i] if past is not None else None
            x, layer_past = block(x, past=block_past, start_pos=start_pos, use_cache=use_cache)
            if use_cache:
                new_past.append(layer_past)
        logits = self.lm_head(self.final_norm(x))
        if use_cache:
            return logits, new_past
        return logits

    def compute_loss(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, y = batch
        if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape or y.numel() == 0:
            raise ValueError("expected matching non-empty 2D input/target tensors")
        if not torch.any(y != -1):
            raise ValueError("target tensor must contain at least one non-ignored label")
        logits = self.forward(x)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-1)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 20, temperature: float = 1.0,
                 top_k: Optional[int] = 50, top_p: float = 1.0, min_p: float = 0.0,
                 repetition_penalty: float = 1.0, seed: Optional[int] = None,
                 eos_token_id: Optional[int] = None, pad_token_id: Optional[int] = None,
                 use_cache: bool = True) -> torch.Tensor:
        """Autoregressive generation with KV cache and reproducible sampling.

        ``temperature <= 0`` selects greedy decoding (deterministic).
        ``seed`` drives a dedicated ``torch.Generator`` — global RNG state
        is never touched, so identical (seed, settings) always reproduce.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if temperature < 0:
            raise ValueError("temperature must be >= 0 (0 means greedy)")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        gen = torch.Generator(device=idx.device)
        if seed is not None:
            gen.manual_seed(int(seed))
        was_training = self.training
        self.eval()
        try:
            input_ids = idx
            if use_cache:
                logits, past = self.forward(input_ids, use_cache=True)
                start_pos = input_ids.shape[1]
            else:
                past, start_pos = None, 0
            finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
            for _ in range(max_new_tokens):
                if not use_cache:
                    cond = input_ids[:, -self.config.context_length:]
                    logits = self.forward(cond)
                next_logits = logits[:, -1, :].clone()
                if repetition_penalty != 1.0:
                    for b in range(input_ids.shape[0]):
                        seen = torch.unique(input_ids[b])
                        vals = next_logits[b, seen]
                        adjusted = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
                        next_logits[b, seen] = adjusted
                if temperature == 0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / temperature
                    if min_p and min_p > 0:
                        probs = F.softmax(scaled, dim=-1)
                        top_prob = probs.max(dim=-1, keepdim=True).values
                        scaled = scaled.masked_fill(probs < min_p * top_prob, float("-inf"))
                    if top_k is not None and 0 < top_k < scaled.shape[-1]:
                        kth = torch.topk(scaled, k=top_k, dim=-1).values[:, -1].unsqueeze(-1)
                        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
                    if top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                        cum = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                        remove = cum > top_p
                        remove[..., 1:] = remove[..., :-1].clone()
                        remove[..., 0] = False
                        scaled.scatter_(1, sorted_idx, sorted_logits.masked_fill(remove, float("-inf")))
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1, generator=gen)
                if eos_token_id is not None:
                    fill = eos_token_id if pad_token_id is None else pad_token_id
                    next_token = torch.where(finished.unsqueeze(1), torch.full_like(next_token, fill), next_token)
                    finished = finished | next_token.squeeze(1).eq(eos_token_id)
                input_ids = torch.cat([input_ids, next_token], dim=1)
                if _ >= max_new_tokens - 1:
                    break
                if use_cache:
                    logits, past = self.forward(next_token, past=past, start_pos=start_pos, use_cache=True)
                    start_pos += 1
                if eos_token_id is not None and bool(torch.all(finished)):
                    break
            return input_ids
        finally:
            self.train(was_training)

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        try:
            return next(self.parameters()).device
        except StopIteration:
            return self.config.device
