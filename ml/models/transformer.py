"""Veyra Labs — Configurable decoder-only Transformer (PyTorch)."""
from __future__ import annotations

import math
from collections.abc import Iterator
import torch
import torch.nn as nn
from torch.nn import functional as F


class Config:
    """Model hyperparameters, including explicit architecture identity."""
    def __init__(self, vocab_size: int = 4096, context_length: int = 128,
                 embed_dim: int = 128, num_layers: int = 4,
                 num_heads: int = 4, hidden_dim: int = 256,
                 dropout: float = 0.1, device: str = "cpu",
                 num_kv_heads: int | None = None,
                 positional_encoding: str = "rope",
                 normalization: str = "rmsnorm",
                 feed_forward_type: str = "swiglu",
                 architecture_version: str = "veyra-prime-0.2"):
        if vocab_size <= 0 or context_length <= 0 or embed_dim <= 0 or num_layers <= 0:
            raise ValueError("vocab_size, context_length, embed_dim, and num_layers must be positive")
        if num_heads <= 0 or embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by a positive num_heads")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if positional_encoding not in {"rope", "learned"}:
            raise ValueError("positional_encoding must be 'rope' or 'learned'")
        if normalization not in {"rmsnorm", "layernorm"}:
            raise ValueError("normalization must be 'rmsnorm' or 'layernorm'")
        if feed_forward_type not in {"swiglu", "gelu"}:
            raise ValueError("feed_forward_type must be 'swiglu' or 'gelu'")
        if not architecture_version:
            raise ValueError("architecture_version must not be empty")
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.head_dim = embed_dim // num_heads
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if self.num_kv_heads <= 0 or num_heads % self.num_kv_heads:
            raise ValueError("num_kv_heads must be a positive divisor of num_heads")
        if positional_encoding == "rope" and self.head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        self.dropout = dropout
        self.device = torch.device(device) if device != "cpu" else torch.device("cpu")
        self.positional_encoding = positional_encoding
        self.normalization = normalization
        self.feed_forward_type = feed_forward_type
        self.architecture_version = architecture_version

    def param_estimate(self) -> int:
        emb = self.vocab_size * self.embed_dim
        if self.positional_encoding == "learned":
            emb += self.context_length * self.embed_dim
        kv_width = self.num_kv_heads * self.head_dim
        attention = self.embed_dim**2 + 2 * self.embed_dim * kv_width + self.embed_dim**2
        if self.feed_forward_type == "gelu":
            feed_forward = (
                self.embed_dim * self.hidden_dim + self.hidden_dim
                + self.hidden_dim * self.embed_dim + self.embed_dim
            )
        else:
            feed_forward = 3 * self.embed_dim * self.hidden_dim
        norm_width = self.embed_dim * (2 if self.normalization == "layernorm" else 1)
        layer_norms = 2 * norm_width
        final_norm = norm_width
        return emb + self.num_layers * (attention + feed_forward + layer_norms) + final_norm


class RotaryPositionalEmbedding(nn.Module):
    """Apply rotary position embeddings to tensors shaped (batch, heads, seq, dim)."""
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        positions = position_ids.to(device=x.device, dtype=torch.float32)
        frequencies = positions.unsqueeze(-1) * self.inv_freq.to(x.device)
        cos = frequencies.cos()
        sin = frequencies.sin()
        if positions.ndim == 1:
            cos = cos.unsqueeze(0).unsqueeze(0)
            sin = sin.unsqueeze(0).unsqueeze(0)
        else:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        x1, x2 = x[..., ::2], x[..., 1::2]
        result = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return result.flatten(-2).to(dtype=x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
        return normalized * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.num_heads
        self.n_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.qkv = nn.Linear(config.embed_dim, config.embed_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.rope = RotaryPositionalEmbedding(self.head_dim) if config.positional_encoding == "rope" else None
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        q_size = self.n_heads * self.head_dim
        q, k, v = self.qkv(x).split((q_size, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.rope is not None:
            q = self.rope(q, position_ids)
            k = self.rope(k, position_ids)
        past_length = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_length = past_k.shape[-2]
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        present = (k, v) if use_cache else None

        if self.n_kv_heads != self.n_heads:
            groups = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        attention_mask = None
        is_causal = past_length == 0 and T > 1
        if past_length and T > 1:
            query_positions = past_length + torch.arange(T, device=x.device)
            key_positions = torch.arange(k.shape[-2], device=x.device)
            attention_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        out = self.resid_dropout(out)
        return out, present


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.1,
                 feed_forward_type: str = "swiglu"):
        super().__init__()
        self.feed_forward_type = feed_forward_type
        if feed_forward_type == "gelu":
            self.net = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim),
                nn.Dropout(dropout),
            )
        else:
            self.gate_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
            self.up_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
            self.down_proj = nn.Linear(hidden_dim, embed_dim, bias=False)
            self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.feed_forward_type == "gelu":
            return self.net(x)
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        norm = nn.LayerNorm if config.normalization == "layernorm" else RMSNorm
        self.ln1 = norm(config.embed_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = norm(config.embed_dim)
        self.ffn = FeedForward(config.embed_dim, config.hidden_dim, config.dropout, config.feed_forward_type)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn, present = self.attn(self.ln1(x), position_ids, past_key_value, use_cache)
        x = x + attn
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
        self.pos_embed = (
            nn.Embedding(config.context_length, config.embed_dim)
            if config.positional_encoding == "learned"
            else None
        )
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        norm = nn.LayerNorm if config.normalization == "layernorm" else RMSNorm
        self.ln_final = norm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        # Clean single-allocation initialization and explicit weight tying
        self.apply(self._init_weights)
        self.lm_head.weight = self.tok_embed.weight
        residual_std = 0.02 / math.sqrt(2 * config.num_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            if block.ffn.feed_forward_type == "gelu":
                nn.init.normal_(block.ffn.net[3].weight, mean=0.0, std=residual_std)
            else:
                nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=residual_std)
        self.param_estimate_ = sum(parameter.numel() for parameter in self.parameters())
        if self.param_estimate_ != config.param_estimate():
            raise RuntimeError(
                f"Parameter estimate mismatch: config={config.param_estimate()}, model={self.param_estimate_}"
            )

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
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]:
        if idx.ndim != 2 or idx.shape[1] == 0:
            raise ValueError("idx must be a non-empty 2D tensor of token IDs")
        B, T = idx.shape
        if torch.any((idx < 0) | (idx >= self.config.vocab_size)):
            raise ValueError("idx contains token IDs outside the model vocabulary")
        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError("past_key_values must contain one entry per transformer layer")
        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
        if past_length + T > self.config.context_length:
            raise ValueError(f"Cached sequence length exceeds max {self.config.context_length}")
        positions = torch.arange(past_length, past_length + T, device=idx.device)
        x = self.tok_embed(idx)
        if self.pos_embed is not None:
            x = x + self.pos_embed(positions).unsqueeze(0)
        presents = []
        for index, block in enumerate(self.blocks):
            layer_past = None if past_key_values is None else past_key_values[index]
            x, present = block(x, positions, layer_past, use_cache)
            if use_cache:
                presents.append(present)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        return (logits, tuple(presents)) if use_cache else logits

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 20,
                 temperature: float = 1.0, top_k: int | None = 50,
                 top_p: float = 1.0, seed: int | None = None,
                 eos_token_id: int | None = None,
                 pad_token_id: int | None = None,
                 repetition_penalty: float = 1.0) -> torch.Tensor:
        """Return the prompt followed by tokens sampled from the model."""
        generated = [
            *self.generate_stream(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                repetition_penalty=repetition_penalty,
            )
        ]
        return torch.cat((idx, *generated), dim=1) if generated else idx

    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        top_k: int | None = 50,
        top_p: float = 1.0,
        seed: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        repetition_penalty: float = 1.0,
    ) -> Iterator[torch.Tensor]:
        """Yield sampled token tensors incrementally using the KV cache."""
        if idx.ndim != 2 or idx.shape[1] == 0:
            raise ValueError("idx must be a non-empty 2D tensor of token IDs")
        if torch.any((idx < 0) | (idx >= self.config.vocab_size)):
            raise ValueError("idx contains token IDs outside the model vocabulary")
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and greater than zero")
        if top_k is not None and (not isinstance(top_k, int) or top_k <= 0):
            raise ValueError("top_k must be a positive integer or None")
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not math.isfinite(repetition_penalty) or repetition_penalty < 1:
            raise ValueError("repetition_penalty must be finite and at least 1")
        if eos_token_id is not None and not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError(f"eos_token_id must be in [0, {self.config.vocab_size})")
        if pad_token_id is not None and not 0 <= pad_token_id < self.config.vocab_size:
            raise ValueError(f"pad_token_id must be in [0, {self.config.vocab_size})")
        if idx.shape[1] > self.config.context_length:
            raise ValueError(
                f"Input length {idx.shape[1]} exceeds context length {self.config.context_length}"
            )
        if idx.shape[1] + max_new_tokens > self.config.context_length:
            raise ValueError(
                f"Input length {idx.shape[1]} plus max_new_tokens {max_new_tokens} "
                f"exceeds context length {self.config.context_length}"
            )
        generator = None
        if seed is not None:
            generator = torch.Generator(device=idx.device)
            generator.manual_seed(seed)
        finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
        cache = None
        with torch.no_grad():
            for _ in range(max_new_tokens):
                if cache is None or cache[0][0].shape[-2] >= self.config.context_length:
                    context = idx[:, -self.config.context_length:]
                    logits, cache = self.forward(context, use_cache=True)
                else:
                    logits, cache = self.forward(idx[:, -1:], cache, use_cache=True)
                logits = logits[:, -1, :].clone() / temperature
                if repetition_penalty != 1.0:
                    for batch_index in range(idx.shape[0]):
                        seen = idx[batch_index].unique()
                        seen_logits = logits[batch_index, seen]
                        logits[batch_index, seen] = torch.where(
                            seen_logits < 0,
                            seen_logits * repetition_penalty,
                            seen_logits / repetition_penalty,
                        )
                if top_k is not None:
                    values, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                    logits.masked_fill_(logits < values[:, -1:], float("-inf"))
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                    cumulative_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cumulative_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    logits.scatter_(1, sorted_indices, sorted_logits.masked_fill(remove, float("-inf")))
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1, generator=generator)
                if eos_token_id is not None:
                    fill_token_id = eos_token_id if pad_token_id is None else pad_token_id
                    fill = torch.full_like(next_token, fill_token_id)
                    next_token = torch.where(finished.unsqueeze(1), fill, next_token)
                    finished |= next_token.squeeze(1).eq(eos_token_id)
                idx = torch.cat([idx, next_token], dim=1)
                yield next_token
                if eos_token_id is not None and torch.all(finished):
                    break

    def compute_loss(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, y = batch
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError(f"Expected 2D input and target tensors, got {x.ndim}D and {y.ndim}D")
        if x.shape != y.shape:
            raise ValueError(f"Input and target shapes must match after shifting, got {tuple(x.shape)} and {tuple(y.shape)}")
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
