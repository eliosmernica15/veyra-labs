#!/usr/bin/env python3
"""Veyra-005 / Veyra-006 Next-Generation Foundation Model Architecture.

Implements a modern, research-grade decoder-only Transformer backbone featuring:
- Pre-normalization with RMSNorm (Zhang & Sennrich, 2019)
- Rotary Positional Embeddings (RoPE, Su et al., 2021) integrated directly into Q and K
- SwiGLU gated feed-forward networks (Shazeer, 2020)
- Grouped Query Attention (GQA, Ainslie et al., 2023)
- PyTorch scaled_dot_product_attention (FlashAttention / Memory-Efficient / Math kernels)
- Optional Sparse Mixture-of-Experts (MoE) feed-forward layers (Veyra-006-MoE research track)
- Explicit Prefill + Incremental KV Cache decoding with exact equivalence to uncached forward
- Configurable sampling: temperature, top-k, top-p, repetition/frequency/presence penalties, EOS & stop sequences
- Exact parameter count & hardware memory estimator
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


@dataclass
class Veyra005Config:
    """Configuration for Veyra-005 (dense) and Veyra-006 (sparse MoE) foundation models."""
    architecture_version: str = "veyra-005"
    vocab_size: int = 4096
    context_length: int = 512
    embed_dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 2
    intermediate_dim: int = 688  # Multiple of 16 (~8/3 * embed_dim for SwiGLU)
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling_factor: float = 1.0
    dropout: float = 0.0
    attention_bias: bool = False
    ffn_bias: bool = False
    tie_word_embeddings: bool = True
    init_std: float = 0.02
    gradient_checkpointing: bool = False
    # MoE parameters (active when architecture_version == "veyra-006-moe" or num_experts > 1)
    num_experts: int = 1
    num_experts_per_tok: int = 1
    moe_aux_loss_coef: float = 0.01
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.context_length <= 0 or self.embed_dim <= 0:
            raise ValueError("vocab_size, context_length, and embed_dim must be positive")
        if self.num_layers <= 0 or self.num_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("num_layers, num_heads, and num_kv_heads must be positive")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})")
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for Rotary Positional Embeddings")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads}) for GQA"
            )
        if self.num_experts < 1 or not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError("Invalid MoE expert configuration")

    @property
    def num_key_value_groups(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def hidden_dim(self) -> int:
        """Alias for compatibility with legacy callers inspecting `config.hidden_dim`."""
        return self.intermediate_dim

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["head_dim"] = self.head_dim
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Veyra005Config":
        valid_keys = {
            "architecture_version", "vocab_size", "context_length", "embed_dim",
            "num_layers", "num_heads", "num_kv_heads", "intermediate_dim",
            "norm_eps", "rope_theta", "rope_scaling_factor", "dropout",
            "attention_bias", "ffn_bias", "tie_word_embeddings", "init_std",
            "gradient_checkpointing", "num_experts", "num_experts_per_tok",
            "moe_aux_loss_coef", "device",
        }
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if "intermediate_dim" not in filtered and "hidden_dim" in data:
            filtered["intermediate_dim"] = int(data["hidden_dim"])
        if "num_kv_heads" not in filtered and "num_heads" in filtered:
            filtered["num_kv_heads"] = int(filtered["num_heads"])
        return cls(**filtered)

    def param_estimate(self) -> int:
        """Exact analytical parameter count matching `sum(p.numel() for p in model.parameters())`."""
        emb = self.vocab_size * self.embed_dim
        head = 0 if self.tie_word_embeddings else (self.embed_dim * self.vocab_size)

        kv_dim = self.num_kv_heads * self.head_dim
        q_params = self.embed_dim * self.embed_dim + (self.embed_dim if self.attention_bias else 0)
        k_params = self.embed_dim * kv_dim + (kv_dim if self.attention_bias else 0)
        v_params = self.embed_dim * kv_dim + (kv_dim if self.attention_bias else 0)
        o_params = self.embed_dim * self.embed_dim + (self.embed_dim if self.attention_bias else 0)
        attn_params = q_params + k_params + v_params + o_params

        single_swiglu = (
            3 * self.embed_dim * self.intermediate_dim
            + (2 * self.intermediate_dim + self.embed_dim if self.ffn_bias else 0)
        )
        if self.num_experts > 1:
            router_params = self.embed_dim * self.num_experts
            ffn_params = router_params + self.num_experts * single_swiglu
        else:
            ffn_params = single_swiglu

        norms_per_layer = 2 * self.embed_dim
        final_norm = self.embed_dim
        return emb + self.num_layers * (attn_params + ffn_params + norms_per_layer) + final_norm + head


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in fp32 for numerical stability)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Exact Rotary Positional Embedding (RoPE) with dynamic sequence extension and position offsets."""

    def __init__(self, head_dim: int, max_position_embeddings: int = 2048, theta: float = 10000.0, scaling_factor: float = 1.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        self.head_dim = head_dim
        self.theta = theta
        self.scaling_factor = scaling_factor
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_seq_len = 0
        self._build_cache(max_position_embeddings, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        self._cached_seq_len = seq_len
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        if self.scaling_factor != 1.0 and self.scaling_factor > 0:
            t = t / self.scaling_factor
        freqs = torch.outer(t, self.inv_freq.to(device))  # (seq_len, head_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device, position_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        needed_len = seq_len
        if position_ids is not None and position_ids.numel() > 0:
            needed_len = max(needed_len, int(position_ids.max().item()) + 1)
        if needed_len > self._cached_seq_len or self.cos_cached.device != device:
            self._build_cache(max(needed_len, self._cached_seq_len * 2), device=device)
        if position_ids is not None:
            # position_ids: (B, T) -> (B, 1, T, D)
            cos = self.cos_cached[position_ids].unsqueeze(1)
            sin = self.sin_cached[position_ids].unsqueeze(1)
            return cos, sin
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE rotation to query and key tensors of shape (B, H, T, D)."""
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q_fp32 = q.float()
    k_fp32 = k.float()
    q_embed = (q_fp32 * cos) + (rotate_half(q_fp32) * sin)
    k_embed = (k_fp32 * cos) + (rotate_half(k_fp32) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class LayerKVCache:
    """Per-layer Key/Value cache supporting prefill and incremental decode.

    Optional ``window`` bounds retained tokens to the most recent ``window``
    entries (sliding window): memory stays O(window) while the stream can
    run arbitrarily long. ``window=None`` (default) keeps legacy unbounded
    behaviour byte-for-byte.
    """

    def __init__(self, window: Optional[int] = None) -> None:
        if window is not None and int(window) < 1:
            raise ValueError("window must be >= 1 or None")
        self.window = window
        self.key: Optional[torch.Tensor] = None
        self.value: Optional[torch.Tensor] = None

    @property
    def seq_length(self) -> int:
        return 0 if self.key is None else int(self.key.shape[2])

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.key is None or self.value is None:
            self.key = key_states
            self.value = value_states
        else:
            self.key = torch.cat([self.key, key_states], dim=2)
            self.value = torch.cat([self.value, value_states], dim=2)
        if self.window is not None and self.key.shape[2] > self.window:
            self.key = self.key[:, :, -self.window :, :].contiguous()
            self.value = self.value[:, :, -self.window :, :].contiguous()
        return self.key, self.value

    def crop(self, max_length: int) -> None:
        if self.key is not None and self.key.shape[2] > max_length:
            self.key = self.key[:, :, -max_length:, :].contiguous()
            self.value = self.value[:, :, -max_length:, :].contiguous()


class VeyraKVCache:
    """Multi-layer KV cache container with memory reporting."""

    def __init__(self, num_layers: int, window: Optional[int] = None) -> None:
        self.layers: List[LayerKVCache] = [LayerKVCache(window=window) for _ in range(num_layers)]

    @property
    def seq_length(self) -> int:
        return self.layers[0].seq_length if self.layers else 0

    def crop(self, max_length: int) -> None:
        for layer in self.layers:
            layer.crop(max_length)

    def memory_bytes(self) -> int:
        total = 0
        for layer in self.layers:
            if layer.key is not None and layer.value is not None:
                total += layer.key.numel() * layer.key.element_size()
                total += layer.value.numel() * layer.value.element_size()
        return total


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads (B, H_kv, S, D) -> (B, H_q, S, D) for Grouped Query Attention."""
    if n_rep == 1:
        return hidden_states
    bsz, num_kv_heads, slen, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(bsz, num_kv_heads, n_rep, slen, head_dim)
    return expanded.reshape(bsz, num_kv_heads * n_rep, slen, head_dim)


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention with RoPE, KV caching, and PyTorch SDPA / FlashAttention."""

    def __init__(self, config: Veyra005Config):
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.embed_dim = config.embed_dim
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.embed_dim, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.embed_dim, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.embed_dim, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.embed_dim, bias=config.attention_bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_cache: Optional[LayerKVCache] = None,
        return_attention_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len, _ = x.shape

        q = self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        past_len = layer_cache.seq_length if layer_cache is not None else 0
        if layer_cache is not None:
            k, v = layer_cache.update(k, v)

        kv_len = k.shape[2]
        k_full = repeat_kv(k, self.num_kv_groups)
        v_full = repeat_kv(v, self.num_kv_groups)

        attn_weights_out: Optional[torch.Tensor] = None
        if return_attention_weights:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k_full.transpose(-2, -1)) * scale
            causal = self._build_causal_bool_mask(q_len, kv_len, past_len, x.device)
            scores = scores.masked_fill(~causal, float("-inf"))
            if attention_mask is not None:
                # attention_mask: (B, kv_len) with 1 for valid, 0 for pad
                pad_mask = attention_mask[:, None, None, :kv_len].bool()
                scores = scores.masked_fill(~pad_mask, float("-inf"))
            attn_probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            if self.training and self.dropout > 0.0:
                attn_probs = F.dropout(attn_probs, p=self.dropout, training=True)
            attn_output = torch.matmul(attn_probs, v_full)
            attn_weights_out = attn_probs.detach()
        else:
            dropout_p = self.dropout if self.training else 0.0
            if attention_mask is None and past_len == 0:
                attn_output = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=None, dropout_p=dropout_p, is_causal=True
                )
            elif attention_mask is None and q_len == 1:
                # Single-token incremental decode attends to all cached <= current positions
                attn_output = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=None, dropout_p=dropout_p, is_causal=False
                )
            else:
                causal = self._build_causal_bool_mask(q_len, kv_len, past_len, x.device)
                if attention_mask is not None:
                    pad_mask = attention_mask[:, None, None, :kv_len].bool()
                    combined_mask = causal & pad_mask
                else:
                    combined_mask = causal
                attn_output = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=combined_mask, dropout_p=dropout_p, is_causal=False
                )

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.embed_dim)
        out = self.resid_dropout(self.o_proj(attn_output))
        return out, attn_weights_out

    @staticmethod
    def _build_causal_bool_mask(q_len: int, kv_len: int, past_len: int, device: torch.device) -> torch.Tensor:
        """Return bool mask (1, 1, q_len, kv_len) where True means attention is permitted."""
        q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
        k_pos = torch.arange(0, kv_len, device=device).unsqueeze(0)
        return (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network: down_proj(SiLU(gate_proj(x)) * up_proj(x))."""

    def __init__(self, embed_dim: int, intermediate_dim: int, bias: bool = False, dropout: float = 0.0):
        super().__init__()
        self.gate_proj = nn.Linear(embed_dim, intermediate_dim, bias=bias)
        self.up_proj = nn.Linear(embed_dim, intermediate_dim, bias=bias)
        self.down_proj = nn.Linear(intermediate_dim, embed_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        activated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(activated))


class SparseMoEFFN(nn.Module):
    """Top-k Sparse Mixture-of-Experts SwiGLU layer with load-balancing auxiliary loss (Veyra-006-MoE)."""

    def __init__(self, config: Veyra005Config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.router = nn.Linear(config.embed_dim, config.num_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLUFFN(config.embed_dim, config.intermediate_dim, bias=config.ffn_bias, dropout=config.dropout)
            for _ in range(config.num_experts)
        ])
        self.last_aux_loss: torch.Tensor = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        flat_x = x.reshape(-1, dim)  # (N, D)
        router_logits = self.router(flat_x)  # (N, E)
        routing_probs = F.softmax(router_logits.float(), dim=-1)

        top_probs, top_indices = torch.topk(routing_probs, k=self.top_k, dim=-1)  # (N, K)
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        top_probs = top_probs.to(x.dtype)

        # Switch-Transformer load-balancing auxiliary loss: E * sum(f_i * P_i)
        expert_mask = F.one_hot(top_indices[:, 0], num_classes=self.num_experts).float()
        tokens_per_expert = expert_mask.mean(dim=0)
        mean_prob_per_expert = routing_probs.mean(dim=0)
        self.last_aux_loss = (self.num_experts * torch.sum(tokens_per_expert * mean_prob_per_expert)).to(x.dtype)

        output = torch.zeros_like(flat_x)
        for expert_idx, expert in enumerate(self.experts):
            token_idx, k_pos = torch.where(top_indices == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(flat_x[token_idx])
            weights = top_probs[token_idx, k_pos].unsqueeze(-1)
            output.index_add_(0, token_idx, expert_out * weights)

        return output.view(bsz, seq_len, dim)


class Veyra005Block(nn.Module):
    """Pre-RMSNorm Transformer decoder block."""

    def __init__(self, config: Veyra005Config):
        super().__init__()
        self.attn_norm = RMSNorm(config.embed_dim, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.embed_dim, eps=config.norm_eps)
        if config.num_experts > 1:
            self.ffn: nn.Module = SparseMoEFFN(config)
        else:
            self.ffn = SwiGLUFFN(
                config.embed_dim,
                config.intermediate_dim,
                bias=config.ffn_bias,
                dropout=config.dropout,
            )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_cache: Optional[LayerKVCache] = None,
        return_attention_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            layer_cache=layer_cache,
            return_attention_weights=return_attention_weights,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, attn_weights


class Veyra005ForCausalLM(nn.Module):
    """Veyra-005 / Veyra-006 Next-Generation Causal Language Model."""

    def __init__(self, config: Optional[Veyra005Config] = None):
        super().__init__()
        self.config = config or Veyra005Config()
        self.tok_embed = nn.Embedding(self.config.vocab_size, self.config.embed_dim)
        self.emb_dropout = nn.Dropout(self.config.dropout)
        self.rotary_emb = RotaryEmbedding(
            head_dim=self.config.head_dim,
            max_position_embeddings=max(self.config.context_length * 2, 512),
            theta=self.config.rope_theta,
            scaling_factor=self.config.rope_scaling_factor,
        )
        self.blocks = nn.ModuleList([Veyra005Block(self.config) for _ in range(self.config.num_layers)])
        self.norm_final = RMSNorm(self.config.embed_dim, eps=self.config.norm_eps)
        self.lm_head = nn.Linear(self.config.embed_dim, self.config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Depth-scaled residual projection initialization: std / sqrt(2 * num_layers)
        residual_std = self.config.init_std / math.sqrt(2.0 * self.config.num_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=residual_std)
            if isinstance(block.ffn, SwiGLUFFN):
                nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=residual_std)
            elif isinstance(block.ffn, SparseMoEFFN):
                for expert in block.ffn.experts:
                    nn.init.normal_(expert.down_proj.weight, mean=0.0, std=residual_std)

        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embed.weight

        self.param_estimate_ = self.config.param_estimate()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embed.weight

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def get_moe_aux_loss(self) -> torch.Tensor:
        if self.config.num_experts <= 1:
            return torch.tensor(0.0, device=self.device)
        losses = [
            block.ffn.last_aux_loss
            for block in self.blocks
            if isinstance(block.ffn, SparseMoEFFN)
        ]
        if not losses:
            return torch.tensor(0.0, device=self.device)
        return self.config.moe_aux_loss_coef * torch.stack(losses).mean()

    def forward(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[VeyraKVCache] = None,
        use_cache: bool = False,
        return_dict: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Any:
        if idx.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got {idx.ndim}D")
        bsz, seq_len = idx.shape
        past_len = kv_cache.seq_length if kv_cache is not None else 0
        if past_len + seq_len > self.config.context_length and kv_cache is None:
            raise ValueError(
                f"Sequence length {seq_len} exceeds configured context_length {self.config.context_length}"
            )

        if use_cache and kv_cache is None:
            kv_cache = VeyraKVCache(self.config.num_layers)

        if position_ids is None:
            if attention_mask is not None and past_len == 0:
                # Derive right/left padding-aware positions from attention_mask
                position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            else:
                position_ids = torch.arange(past_len, past_len + seq_len, device=idx.device).unsqueeze(0).expand(bsz, seq_len)

        x = self.emb_dropout(self.tok_embed(idx))
        cos, sin = self.rotary_emb(past_len + seq_len, device=idx.device, position_ids=position_ids)

        all_attentions: List[torch.Tensor] = []
        all_hidden_states: List[torch.Tensor] = []
        if output_hidden_states:
            all_hidden_states.append(x.detach())

        for layer_idx, block in enumerate(self.blocks):
            layer_cache = kv_cache.layers[layer_idx] if kv_cache is not None else None
            if self.config.gradient_checkpointing and self.training and layer_cache is None and not output_attentions:
                def _block_fn(hidden: torch.Tensor, blk: Veyra005Block = block) -> torch.Tensor:
                    out_h, _ = blk(hidden, cos, sin, attention_mask, None, False)
                    return out_h
                x = grad_checkpoint(_block_fn, x, use_reentrant=False)
                attn_w = None
            else:
                x, attn_w = block(
                    x,
                    cos=cos,
                    sin=sin,
                    attention_mask=attention_mask,
                    layer_cache=layer_cache,
                    return_attention_weights=output_attentions,
                )
            if output_hidden_states:
                all_hidden_states.append(x.detach())
            if output_attentions and attn_w is not None:
                all_attentions.append(attn_w)

        x = self.norm_final(x)
        logits = self.lm_head(x)

        if not return_dict and not use_cache and not output_attentions and not output_hidden_states:
            return logits

        return {
            "logits": logits,
            "kv_cache": kv_cache,
            "attentions": all_attentions if output_attentions else None,
            "hidden_states": all_hidden_states if output_hidden_states else None,
            "moe_aux_loss": self.get_moe_aux_loss() if self.config.num_experts > 1 else None,
        }

    def compute_loss(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x, y = batch
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError(f"Expected 2D input and target tensors, got {x.ndim}D and {y.ndim}D")
        if x.shape != y.shape:
            raise ValueError(f"Input and target shapes must match, got {tuple(x.shape)} vs {tuple(y.shape)}")
        if y.numel() == 0 or not torch.any(y != -1):
            raise ValueError("Target tensor must contain at least one non-ignored label")
        invalid_labels = (y != -1) & ((y < 0) | (y >= self.config.vocab_size))
        if torch.any(invalid_labels):
            raise ValueError(f"Targets must be -1 or token IDs in [0, {self.config.vocab_size})")

        logits = self.forward(x, attention_mask=attention_mask)
        ce_loss = F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size),
            y.reshape(-1),
            ignore_index=-1,
            reduction="mean",
        )
        if self.config.num_experts > 1:
            ce_loss = ce_loss + self.get_moe_aux_loss()
        return ce_loss

    @staticmethod
    def _apply_penalties(
        logits: torch.Tensor,
        generated_ids: torch.Tensor,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
    ) -> torch.Tensor:
        bsz, vocab_size = logits.shape
        if repetition_penalty != 1.0:
            if repetition_penalty <= 0:
                raise ValueError("repetition_penalty must be > 0")
            score = torch.gather(logits, 1, generated_ids)
            score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
            logits = logits.scatter(1, generated_ids, score)

        if frequency_penalty != 0.0 or presence_penalty != 0.0:
            counts = torch.zeros((bsz, vocab_size), dtype=logits.dtype, device=logits.device)
            ones = torch.ones_like(generated_ids, dtype=logits.dtype)
            counts.scatter_add_(1, generated_ids, ones)
            if frequency_penalty != 0.0:
                logits = logits - frequency_penalty * counts
            if presence_penalty != 0.0:
                logits = logits - presence_penalty * (counts > 0).to(logits.dtype)
        return logits

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
        top_p: float = 1.0,
        do_sample: Optional[bool] = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        seed: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        stop_sequences: Optional[Sequence[Sequence[int]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressive decoding with separated prefill and KV-cached incremental decode."""
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if do_sample is None:
            do_sample = temperature > 0.0
        if do_sample and temperature == 0.0:
            do_sample = False
        if not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if eos_token_id is not None and not (0 <= eos_token_id < self.config.vocab_size):
            raise ValueError(f"eos_token_id must be in [0, {self.config.vocab_size})")
        if pad_token_id is not None and not (0 <= pad_token_id < self.config.vocab_size):
            raise ValueError(f"pad_token_id must be in [0, {self.config.vocab_size})")
        if max_new_tokens <= 0:
            return idx

        was_training = self.training
        self.eval()
        generator: Optional[torch.Generator] = None
        if seed is not None:
            generator = torch.Generator(device=idx.device)
            generator.manual_seed(seed)

        bsz = idx.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=idx.device)
        kv_cache: Optional[VeyraKVCache] = VeyraKVCache(self.config.num_layers) if use_cache else None
        prompt_len = idx.shape[1]

        try:
            for step_idx in range(max_new_tokens):
                if use_cache and kv_cache is not None:
                    # Sliding crop if sequence exceeds context_length
                    if idx.shape[1] > self.config.context_length:
                        # Re-prefill on cropped window to keep RoPE positions consistent with context_length
                        idx_cond = idx[:, -self.config.context_length:]
                        mask_cond = attention_mask[:, -self.config.context_length:] if attention_mask is not None else None
                        kv_cache = VeyraKVCache(self.config.num_layers)
                        out = self.forward(idx_cond, attention_mask=mask_cond, kv_cache=kv_cache, use_cache=True, return_dict=True)
                    elif step_idx == 0:
                        # Prefill phase
                        out = self.forward(idx, attention_mask=attention_mask, kv_cache=kv_cache, use_cache=True, return_dict=True)
                    else:
                        # Decode phase (single new token)
                        last_tok = idx[:, -1:]
                        if attention_mask is not None:
                            pos_ids = (attention_mask.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
                        else:
                            pos_ids = None
                        out = self.forward(
                            last_tok,
                            attention_mask=attention_mask,
                            position_ids=pos_ids,
                            kv_cache=kv_cache,
                            use_cache=True,
                            return_dict=True,
                        )
                    logits = out["logits"][:, -1, :].clone()
                else:
                    idx_cond = idx if idx.shape[1] <= self.config.context_length else idx[:, -self.config.context_length:]
                    mask_cond = attention_mask[:, -self.config.context_length:] if attention_mask is not None else None
                    logits = self.forward(idx_cond, attention_mask=mask_cond)[:, -1, :].clone()

                logits = self._apply_penalties(
                    logits,
                    idx,
                    repetition_penalty=repetition_penalty,
                    frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty,
                )

                if not do_sample:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k is not None and top_k > 0:
                        k_actual = min(top_k, logits.size(-1))
                        top_vals, _ = torch.topk(logits, k_actual, dim=-1)
                        logits = logits.masked_fill(logits < top_vals[:, -1:], float("-inf"))
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                        cumulative_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                        sorted_remove = cumulative_probs > top_p
                        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                        sorted_remove[..., 0] = False
                        remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
                        logits = logits.masked_fill(remove_mask, float("-inf"))
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1, generator=generator)

                if eos_token_id is not None:
                    fill_id = eos_token_id if pad_token_id is None else pad_token_id
                    fill = torch.full_like(next_token, fill_id)
                    next_token = torch.where(finished.unsqueeze(1), fill, next_token)
                    finished |= next_token.squeeze(1).eq(eos_token_id)

                idx = torch.cat([idx, next_token], dim=1)
                if attention_mask is not None:
                    attention_mask = torch.cat(
                        [attention_mask, (~finished).long().unsqueeze(1)], dim=1
                    )

                if stop_sequences:
                    for b in range(bsz):
                        if finished[b]:
                            continue
                        gen_tail = idx[b, prompt_len:].tolist()
                        for seq in stop_sequences:
                            if seq and len(gen_tail) >= len(seq) and gen_tail[-len(seq):] == list(seq):
                                finished[b] = True
                                break

                if torch.all(finished):
                    break
        finally:
            self.train(was_training)

        return idx

    def inspect_3d_topology(self) -> Dict[str, Any]:
        """Return genuine architectural layer/head/parameter breakdown for 3D Studio inspection."""
        layers_info = []
        for idx_l, block in enumerate(self.blocks):
            attn_p = sum(p.numel() for p in block.attn.parameters())
            ffn_p = sum(p.numel() for p in block.ffn.parameters())
            norm_p = sum(p.numel() for p in block.attn_norm.parameters()) + sum(p.numel() for p in block.ffn_norm.parameters())
            layers_info.append({
                "layer_index": idx_l,
                "attention_heads": self.config.num_heads,
                "kv_heads": self.config.num_kv_heads,
                "head_dim": self.config.head_dim,
                "ffn_type": "SparseMoESwiGLU" if self.config.num_experts > 1 else "SwiGLU",
                "num_experts": self.config.num_experts,
                "intermediate_dim": self.config.intermediate_dim,
                "attention_params": attn_p,
                "ffn_params": ffn_p,
                "norm_params": norm_p,
                "total_layer_params": attn_p + ffn_p + norm_p,
            })
        return {
            "architecture_version": self.config.architecture_version,
            "vocab_size": self.config.vocab_size,
            "context_length": self.config.context_length,
            "embed_dim": self.config.embed_dim,
            "num_layers": self.config.num_layers,
            "num_heads": self.config.num_heads,
            "num_kv_heads": self.config.num_kv_heads,
            "head_dim": self.config.head_dim,
            "intermediate_dim": self.config.intermediate_dim,
            "tie_word_embeddings": self.config.tie_word_embeddings,
            "embedding_params": self.tok_embed.weight.numel(),
            "final_norm_params": self.norm_final.weight.numel(),
            "lm_head_params": 0 if self.config.tie_word_embeddings else self.lm_head.weight.numel(),
            "total_parameters": self.num_parameters(),
            "estimated_parameters": self.config.param_estimate(),
            "layers": layers_info,
        }
