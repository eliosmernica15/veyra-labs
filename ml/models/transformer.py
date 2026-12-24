"""Veyra Labs — Configurable decoder-only Transformer (PyTorch).

Supports:
- architecture=legacy  — Veyra-000…004 (LayerNorm, GELU, learnable pos, MHA)
- architecture=veyra005 — RoPE, RMSNorm, SwiGLU, optional GQA, KV cache
- architecture=veyra006 — 005 + RoPE scale, optional MoE SwiGLU, streaming generate
"""
from __future__ import annotations

import math
from typing import Any, Iterator

import torch
import torch.nn as nn
from torch.nn import functional as F

MODERN_ARCHITECTURES = frozenset({"veyra005", "veyra006"})


class Config:
    """Model / training hyperparameters — single source of truth."""

    def __init__(
        self,
        vocab_size: int = 4096,
        context_length: int = 128,
        embed_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        device: str = "cpu",
        architecture: str = "legacy",
        num_kv_heads: int | None = None,
        rope_base: float = 10000.0,
        rope_scale: float = 1.0,
        tie_embeddings: bool = True,
        use_moe: bool = False,
        moe_num_experts: int = 4,
        moe_top_k: int = 2,
        positional_encoding: str = "rope",
        normalization: str = "rmsnorm",
        feed_forward_type: str = "swiglu",
        architecture_version: str | None = None,
    ):
        if architecture not in ("legacy", "veyra005", "veyra006"):
            raise ValueError(f"Unsupported architecture: {architecture!r}")
        if positional_encoding not in ("rope", "rotary", "learned"):
            raise ValueError(f"Unsupported positional_encoding: {positional_encoding!r}")
        if normalization not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unsupported normalization: {normalization!r}")
        if feed_forward_type not in ("swiglu", "gelu"):
            raise ValueError(f"Unsupported feed_forward_type: {feed_forward_type!r}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.head_dim = embed_dim // num_heads
        if positional_encoding in ("rope", "rotary") and self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even attention head dimension")
        self.dropout = dropout
        self.device = torch.device(device) if device != "cpu" else torch.device("cpu")
        self.architecture = architecture
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be a multiple of num_kv_heads "
                f"({self.num_kv_heads}); num_kv_heads must be a divisor of num_heads"
            )
        self.rope_base = rope_base
        if rope_scale <= 0:
            raise ValueError("rope_scale must be positive")
        self.rope_scale = rope_scale
        self.tie_embeddings = tie_embeddings
        self.use_moe = bool(use_moe and architecture == "veyra006")
        self.moe_num_experts = moe_num_experts
        self.moe_top_k = moe_top_k
        if self.use_moe:
            if moe_num_experts < 2:
                raise ValueError("moe_num_experts must be >= 2 when MoE is enabled")
            if not 1 <= moe_top_k <= moe_num_experts:
                raise ValueError("moe_top_k must be in [1, moe_num_experts]")
        # Backward-compatible component fields from the original Veyra Prime API.
        # For the legacy architecture they select the block layout; for the
        # versioned presets they are retained as metadata.
        self.positional_encoding = "rope" if positional_encoding == "rotary" else positional_encoding
        self.normalization = normalization
        self.feed_forward_type = feed_forward_type
        if architecture_version is None:
            architecture_version = {
                "legacy": "veyra-prime-0.2",
                "veyra005": "veyra-005",
                "veyra006": "veyra-006-moe",
            }[architecture]
        self.architecture_version = architecture_version

    @property
    def is_modern(self) -> bool:
        return self.architecture in MODERN_ARCHITECTURES

    @property
    def arch_version(self) -> str:
        """Alias used by V2 tooling that inspects ``config.arch_version``."""
        return self.architecture_version

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "embed_dim": self.embed_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "architecture": self.architecture,
            "num_kv_heads": self.num_kv_heads,
            "rope_base": self.rope_base,
            "rope_scale": self.rope_scale,
            "tie_embeddings": self.tie_embeddings,
            "use_moe": self.use_moe,
            "moe_num_experts": self.moe_num_experts,
            "moe_top_k": self.moe_top_k,
            "positional_encoding": self.positional_encoding,
            "normalization": self.normalization,
            "feed_forward_type": self.feed_forward_type,
            "architecture_version": self.architecture_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        known = {
            "vocab_size", "context_length", "embed_dim", "num_layers", "num_heads",
            "hidden_dim", "dropout", "device", "architecture", "num_kv_heads",
            "rope_base", "rope_scale", "tie_embeddings", "use_moe",
            "moe_num_experts", "moe_top_k", "positional_encoding", "normalization",
            "feed_forward_type", "architecture_version",
        }
        kwargs = {key: data[key] for key in known if key in data}
        if "arch_version" in data and "architecture_version" not in kwargs:
            kwargs["architecture_version"] = data["arch_version"]
        # Old checkpoints omit architecture → legacy path for Veyra-000…004
        kwargs.setdefault("architecture", "legacy")
        return cls(**kwargs)

    @classmethod
    def from_checkpoint(
        cls,
        data: dict[str, Any],
        state_dict_keys: list[str] | None = None,
    ) -> "Config":
        """Rebuild a Config from checkpoint metadata, inferring the layout
        of pre-refactor checkpoints from their parameter names."""
        payload = dict(data)
        if state_dict_keys:
            payload.update(infer_component_config(state_dict_keys))
        return cls.from_dict(payload)

    def param_estimate(self) -> int:
        if self.is_modern:
            emb = self.vocab_size * self.embed_dim
            kv_dim = self.num_kv_heads * self.head_dim
            attn = (
                self.embed_dim * self.embed_dim  # q
                + self.embed_dim * kv_dim  # k
                + self.embed_dim * kv_dim  # v
                + self.embed_dim * self.embed_dim  # o
            )
            # SwiGLU: gate + up + down
            ffn_one = 2 * self.embed_dim * self.hidden_dim + self.hidden_dim * self.embed_dim
            if self.use_moe:
                ffn = self.moe_num_experts * ffn_one + self.embed_dim * self.moe_num_experts
            else:
                ffn = ffn_one
            norms = 2 * self.embed_dim  # RMSNorm weight only
            layer = attn + ffn + norms
            head = 0 if self.tie_embeddings else self.embed_dim * self.vocab_size
            return emb + self.num_layers * layer + self.embed_dim + head  # + final norm
        # Legacy/component layout (mirrors VeyraPrime exactly).
        embed = self.embed_dim
        emb = self.vocab_size * embed
        pos = self.context_length * embed if self.positional_encoding == "learned" else 0
        norm = 2 * embed if self.normalization == "layernorm" else embed
        attn = 4 * embed * embed  # fused qkv + output projection, no bias
        if self.feed_forward_type == "gelu":
            ffn = embed * self.hidden_dim + self.hidden_dim  # up + bias
            ffn += self.hidden_dim * embed + embed  # down + bias
        else:
            ffn = 3 * embed * self.hidden_dim  # SwiGLU gate/up/down
        layer = 2 * norm + attn + ffn
        head = 0 if self.tie_embeddings else embed * self.vocab_size
        return emb + pos + self.num_layers * layer + norm + head


def infer_component_config(state_dict_keys: list[str]) -> dict[str, str]:
    """Infer legacy component choices from saved parameter names.

    Checkpoints written before ``positional_encoding`` / ``normalization`` /
    ``feed_forward_type`` were stored in metadata still contain the module
    names that identify the layout (``pos_embed`` vs ``attn.rope``,
    ``ln1.bias`` vs a weight-only RMSNorm, ``ffn.net`` vs ``ffn.gate_proj``).
    """
    keys = [str(key) for key in state_dict_keys]
    inferred: dict[str, str] = {}
    if any(key == "pos_embed.weight" or key.endswith(".pos_embed.weight") for key in keys):
        inferred["positional_encoding"] = "learned"
    elif any(".rope." in key for key in keys):
        inferred["positional_encoding"] = "rope"
    if any(key.endswith(".ln1.bias") or key == "ln_final.bias" for key in keys):
        inferred["normalization"] = "layernorm"
    elif any(key.endswith(".ln1.weight") or key == "ln_final.weight" for key in keys):
        inferred["normalization"] = "rmsnorm"
    if any(".ffn.net." in key for key in keys):
        inferred["feed_forward_type"] = "gelu"
    elif any(".ffn.gate_proj" in key for key in keys):
        inferred["feed_forward_type"] = "swiglu"
    return inferred


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


class RotaryPositionalEmbedding(nn.Module):
    """RoPE applied to query/key tensors shaped (B, H, T, D)."""

    def __init__(
        self,
        head_dim: int,
        max_len: int = 2048,
        base: float = 10000.0,
        scale: float = 1.0,
        persistent_inv_freq: bool = False,
    ):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even")
        if scale <= 0:
            raise ValueError("RoPE scale must be positive")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        # Historical Veyra Prime checkpoints stored inv_freq; keep it
        # persistent for the legacy layout so those checkpoints load strictly.
        self.register_buffer("inv_freq", inv_freq, persistent=persistent_inv_freq)
        self.scale = float(scale)
        self.max_len = max_len
        self._build_cache(max_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        t = t / self.scale  # linear position interpolation / extrapolation aid
        freqs = torch.outer(t, self.inv_freq)  # (T, D/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, D)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)
        self.max_len = seq_len

    def forward(self, x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        seq_len = x.shape[-2]
        end = position_offset + seq_len
        if end > self.max_len:
            self._build_cache(end)
        cos = self.cos_cached[:, :, position_offset:end, :].to(dtype=x.dtype)
        sin = self.sin_cached[:, :, position_offset:end, :].to(dtype=x.dtype)
        return _apply_rope(x, cos, sin)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class CausalSelfAttention(nn.Module):
    """Veyra Prime multi-head attention with fused QKV.

    Supports both the original learned-position layout and the pre-refactor
    RoPE variant, plus KV caching for incremental decoding.
    """

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.num_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=False)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.rope = (
            RotaryPositionalEmbedding(
                self.head_dim,
                max_len=max(1024, config.context_length),
                base=config.rope_base,
                scale=config.rope_scale,
                persistent_inv_freq=True,
            )
            if config.positional_encoding == "rope"
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            offset = 0 if past_kv is None else past_kv[0].shape[-2]
            q = self.rope(q, position_offset=offset)
            k = self.rope(k, position_offset=offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)
        present = (k, v) if use_cache else None

        key_len = k.shape[-2]
        mask: torch.Tensor | None
        if T == key_len:
            mask = torch.triu(torch.ones(T, key_len, device=x.device), diagonal=1).bool()
        elif T == 1:
            mask = None  # cached decode: one query attends to every past key
        else:
            q_pos = torch.arange(key_len - T, key_len, device=x.device)
            k_pos = torch.arange(key_len, device=x.device)
            mask = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)

        scores = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        out = self.resid_dropout(out)
        return out, present


class GroupedQueryAttention(nn.Module):
    """Veyra-005 attention with RoPE, optional GQA, and KV cache support."""

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.num_heads
        self.n_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.n_rep = self.n_heads // self.n_kv_heads
        kv_dim = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.k_proj = nn.Linear(config.embed_dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.embed_dim, kv_dim, bias=False)
        self.o_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryPositionalEmbedding(
            self.head_dim,
            max_len=config.context_length,
            base=config.rope_base,
            scale=getattr(config, "rope_scale", 1.0),
        )

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        B, H, T, D = x.shape
        x = x[:, :, None, :, :].expand(B, H, self.n_rep, T, D)
        return x.reshape(B, H * self.n_rep, T, D)

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        position_offset = 0 if past_kv is None else past_kv[0].shape[-2]
        q = self.rope(q, position_offset=position_offset)
        k = self.rope(k, position_offset=position_offset)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        present = (k, v) if use_cache else None

        k_attn = self._repeat_kv(k)
        v_attn = self._repeat_kv(v)
        scores = (q @ k_attn.transpose(-2, -1)) * self.scale
        # Causal mask over full key length
        key_len = k_attn.shape[-2]
        query_len = q.shape[-2]
        if query_len == key_len:
            mask = torch.triu(torch.ones(query_len, key_len, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        elif query_len == 1:
            pass  # cached decode: single query attends to all past keys
        else:
            # Rare partial prefix: mask future relative to absolute positions
            q_pos = torch.arange(position_offset, position_offset + query_len, device=x.device)
            k_pos = torch.arange(key_len, device=x.device)
            mask = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = attn @ v_attn
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.o_proj(out))
        return out, present


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SwiGLU(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.gate_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class MoESwiGLU(nn.Module):
    """Top-k Mixture-of-Experts over SwiGLU experts (Veyra-006)."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        num_experts: int,
        top_k: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(embed_dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(embed_dim, hidden_dim, dropout) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        router_logits = self.router(x)
        routing_weights, selected = torch.topk(router_logits, self.top_k, dim=-1)
        routing_weights = F.softmax(routing_weights, dim=-1)
        output = torch.zeros_like(x)
        flat_x = x.reshape(-1, x.shape[-1])
        flat_out = output.reshape(-1, x.shape[-1])
        flat_selected = selected.reshape(-1, self.top_k)
        flat_weights = routing_weights.reshape(-1, self.top_k)
        for expert_idx, expert in enumerate(self.experts):
            mask = flat_selected == expert_idx
            if not mask.any():
                continue
            token_indices, which_k = torch.where(mask)
            expert_in = flat_x.index_select(0, token_indices)
            expert_out = expert(expert_in)
            weights = flat_weights[token_indices, which_k].unsqueeze(-1)
            flat_out.index_add_(0, token_indices, expert_out * weights)
        return flat_out.view_as(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.architecture = config.architecture
        self.is_modern = config.is_modern
        if config.is_modern:
            self.ln1 = RMSNorm(config.embed_dim)
            self.attn = GroupedQueryAttention(config)
            self.ln2 = RMSNorm(config.embed_dim)
            if config.use_moe:
                self.ffn = MoESwiGLU(
                    config.embed_dim,
                    config.hidden_dim,
                    config.moe_num_experts,
                    config.moe_top_k,
                    config.dropout,
                )
            else:
                self.ffn = SwiGLU(config.embed_dim, config.hidden_dim, config.dropout)
        else:
            norm_cls = nn.LayerNorm if config.normalization == "layernorm" else RMSNorm
            self.ln1 = norm_cls(config.embed_dim)
            self.attn = CausalSelfAttention(config)
            self.ln2 = norm_cls(config.embed_dim)
            if config.feed_forward_type == "gelu":
                self.ffn = FeedForward(config.embed_dim, config.hidden_dim, config.dropout)
            else:
                self.ffn = SwiGLU(config.embed_dim, config.hidden_dim, config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, present


class VeyraPrime(nn.Module):
    """Veyra Prime decoder-only Transformer (trainable, real weights)."""

    def __init__(self, config: Config | None = None):
        super().__init__()
        if config is None:
            config = Config()
        self.config = config
        self.tok_embed = nn.Embedding(config.vocab_size, config.embed_dim)
        if config.architecture == "legacy" and config.positional_encoding == "learned":
            self.pos_embed = nn.Embedding(config.context_length, config.embed_dim)
        else:
            self.pos_embed = None
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        if config.is_modern or config.normalization == "rmsnorm":
            self.ln_final = RMSNorm(config.embed_dim)
        else:
            self.ln_final = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embed.weight
        self.param_estimate_ = config.param_estimate()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        B, T = idx.shape
        assert T <= self.config.context_length, (
            f"Sequence length {T} exceeds max {self.config.context_length}"
        )
        tok_emb = self.tok_embed(idx)
        if self.pos_embed is not None:
            past_len = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
            pos = torch.arange(past_len, past_len + T, device=idx.device).unsqueeze(0).expand(B, T)
            if past_len + T > self.config.context_length:
                raise ValueError("Cached generation exceeded context_length")
            x = tok_emb + self.pos_embed(pos)
        else:
            x = tok_emb

        presents: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx, block in enumerate(self.blocks):
            past_kv = None if past_key_values is None else past_key_values[layer_idx]
            x, present = block(x, past_kv=past_kv, use_cache=use_cache)
            if use_cache and present is not None:
                presents.append(present)

        x = self.ln_final(x)
        logits = self.lm_head(x)
        if use_cache:
            return logits, presents
        return logits

    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        top_k: int | None = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressive generation from trained weights. Real inference."""
        for _, idx in self._generate_tokens(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            use_cache=use_cache,
        ):
            pass
        return idx

    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        top_k: int | None = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        use_cache: bool = True,
    ) -> Iterator[torch.Tensor] | Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield decoding steps.

        The legacy layout yields the sampled token; the modern presets keep
        the historical ``(next_token, full_sequence)`` pairs used by cache
        aware consumers.
        """
        for next_token, full in self._generate_tokens(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            use_cache=use_cache,
        ):
            yield (next_token, full) if self.config.is_modern else next_token

    def _generate_tokens(
        self,
        idx: torch.Tensor,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float,
        repetition_penalty: float,
        seed: int | None,
        eos_token_id: int | None,
        pad_token_id: int | None,
        use_cache: bool,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be >= 1.0")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if idx.shape[1] + max_new_tokens > self.config.context_length:
            raise ValueError(
                f"Prompt length {idx.shape[1]} plus max_new_tokens {max_new_tokens} "
                f"exceeds context length {self.config.context_length}"
            )
        if eos_token_id is not None and not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError(f"eos_token_id must be in [0, {self.config.vocab_size})")
        if pad_token_id is not None and not 0 <= pad_token_id < self.config.vocab_size:
            raise ValueError(f"pad_token_id must be in [0, {self.config.vocab_size})")
        if seed is not None:
            torch.manual_seed(seed)

        # KV cache for modern architectures; legacy still crops and re-forwards
        enable_cache = use_cache and self.config.is_modern
        finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
        past_key_values = None

        for _ in range(max_new_tokens):
            if enable_cache and past_key_values is not None:
                idx_cond = idx[:, -1:]
            else:
                idx_cond = (
                    idx if idx.shape[1] <= self.config.context_length
                    else idx[:, -self.config.context_length :]
                )
            if enable_cache:
                logits, past_key_values = self.forward(
                    idx_cond, past_key_values=past_key_values, use_cache=True
                )
            else:
                logits = self.forward(idx_cond)
            logits = logits[:, -1, :] / temperature
            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    seen = torch.unique(idx[b])
                    values = logits[b, seen]
                    logits[b, seen] = torch.where(
                        values > 0, values / repetition_penalty, values * repetition_penalty
                    )
            if top_k is not None and top_k > 0:
                v = logits.size(-1)
                k_actual = min(top_k, v)
                values, _ = torch.topk(logits, k_actual, dim=-1)
                min_val = values[:, -1].unsqueeze(-1)
                logits = torch.where(
                    logits < min_val,
                    torch.tensor(float("-inf"), device=logits.device),
                    logits,
                )
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumsum = sorted_probs.cumsum(dim=-1)
                sorted_indices_to_remove = cumsum > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False
                for b in range(logits.size(0)):
                    delete_indices = sorted_indices[b][sorted_indices_to_remove[b]]
                    if delete_indices.numel() > 0:
                        logits[b, delete_indices] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            if eos_token_id is not None:
                fill_token_id = eos_token_id if pad_token_id is None else pad_token_id
                fill = torch.full_like(next_token, fill_token_id)
                next_token = torch.where(finished.unsqueeze(1), fill, next_token)
                finished |= next_token.squeeze(1).eq(eos_token_id)
            idx = torch.cat([idx, next_token], dim=1)
            if enable_cache and idx.shape[1] > self.config.context_length:
                past_key_values = None
            yield next_token, idx
            if eos_token_id is not None and torch.all(finished):
                break

    def compute_loss(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, y = batch
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError(f"Expected 2D input and target tensors, got {x.ndim}D and {y.ndim}D")
        if x.shape != y.shape:
            raise ValueError(
                f"Input and target shapes must match after shifting, got {tuple(x.shape)} and {tuple(y.shape)}"
            )
        if y.numel() == 0:
            raise ValueError("Target tensor must not be empty")
        if not torch.any(y != -1):
            raise ValueError("Target tensor must contain at least one non-ignored label")
        invalid_labels = (y != -1) & ((y < 0) | (y >= self.config.vocab_size))
        if torch.any(invalid_labels):
            raise ValueError(f"Targets must be -1 or token IDs in [0, {self.config.vocab_size})")

        logits = self.forward(x)
        _, _, vocab_size = logits.shape
        return F.cross_entropy(
            logits.reshape(-1, vocab_size),
            y.reshape(-1),
            ignore_index=-1,
            reduction="mean",
        )

    @property
    def device(self) -> torch.device:
        return self.config.device


def count_parameters(model: VeyraPrime) -> int:
    return sum(p.numel() for p in model.parameters())
