#!/usr/bin/env python3
"""Veyra-007 & Veyra-008 Research Architectures + Live Neural Telemetry (GENESIS Section 3).

Independently versioned research candidates beyond Veyra-005 and Veyra-006:

1. `Veyra007ForCausalLM` (`architecture_version = "veyra-007"` or `"veyra-007-moe"`):
   - **QK-RMSNorm**: Per-head query/key normalization (`q_norm`, `k_norm`) eliminating high-LR logit explosion.
   - **NTK-Aware / Dynamic YaRN-style RoPE Context Scaling**: Smooth inverse-frequency interpolation for extended contexts.
   - **DeepSeek-style Shared + Routed Sparse MoE (`num_shared_experts >= 1`)**: Isolates universal syntactic/factual features in always-active shared SwiGLU experts while routing specialized tokens to Top-$k$ experts with Router Z-Loss + Load-Balancing Loss + Capacity Factor tracking.
   - **Multi-Token Prediction (`mtp_num_heads >= 1`)**: Auxiliary Gloeckle et al. (2024) lightweight lookahead heads predicting $t+2, \dots, t+1+K$ simultaneously during training to densify representation supervision and enable self-speculative decoding, with zero inference overhead when `mtp` heads are bypassed.
   - **Depth-Scaled Residual Initialization**: $\sigma / \sqrt{2 N_{\text{layers}}}$ on `o_proj` and `down_proj`.

2. `Veyra008HybridForCausalLM` (`architecture_version = "veyra-008-hybrid"`):
   - **Hybrid Gated Delta Recurrent Memory + Periodic Full GQA Attention**:
     Alternates $O(T \cdot d_h^2)$ linear-complexity Gated Delta-Rule associative state layers
     ($S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$) with periodic exact RoPE+GQA global-retrieval layers (e.g., every 4th layer), achieving constant-size recurrent state on linear layers while retaining exact in-context copying on full attention layers.

3. `NeuralDiagnosticsInspector`:
   - Instruments live forward & backward passes to measure activation mean/std/kurtosis, per-layer gradient norms, attention Shannon entropy, expert utilization & routing Gini/CV imbalance, numerical NaN/Inf health, and representation effective-rank collapse.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F

from ml.models.veyra005 import RMSNorm, SwiGLUFFN as SwiGLUFeedForward, VeyraKVCache


@dataclass
class VeyraModelOutput:
    """Typed output container supporting both attribute access (`out.logits`) and dict-style access (`out['logits']`)."""

    logits: torch.Tensor
    kv_cache: Optional[VeyraKVCache] = None
    router_aux_loss: Optional[torch.Tensor] = None
    attentions: Optional[List[torch.Tensor]] = None
    hidden_states: Optional[List[torch.Tensor]] = None

    def __getitem__(self, key: str) -> Any:
        if key == "past_key_values":
            return self.kv_cache
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        if key == "past_key_values":
            return self.kv_cache if self.kv_cache is not None else default
        return getattr(self, key, default)


@dataclass
class Veyra007Config:
    architecture_version: str = "veyra-007"  # "veyra-007" | "veyra-007-moe" | "veyra-008-hybrid"
    vocab_size: int = 4096
    context_length: int = 512
    embed_dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 2
    intermediate_dim: int = 688
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_ntk_alpha: float = 1.0
    qk_norm: bool = True
    tie_word_embeddings: bool = True
    init_std: float = 0.02
    # Multi-Token Prediction (MTP) auxiliary lookahead depth (0 = standard next-token only, >=1 = predict t+2..t+1+K)
    mtp_num_heads: int = 1
    mtp_loss_weight: float = 0.25
    # Shared + Routed Sparse MoE parameters (when num_routed_experts > 0)
    num_shared_experts: int = 0
    num_routed_experts: int = 0
    num_experts_per_tok: int = 2
    expert_capacity_factor: float = 1.25
    moe_balance_loss_coef: float = 0.01
    moe_z_loss_coef: float = 0.001
    # Veyra-008 Hybrid parameters (every `full_attn_interval`-th layer uses exact GQA; others use Gated Delta Linear Memory)
    hybrid_linear_attention: bool = False
    full_attn_interval: int = 4
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.num_routed_experts > 0:
            if not (1 <= self.num_experts_per_tok <= self.num_routed_experts):
                raise ValueError("num_experts_per_tok must be in [1, num_routed_experts]")
            if self.architecture_version == "veyra-007":
                self.architecture_version = "veyra-007-moe"
        if self.hybrid_linear_attention and self.architecture_version == "veyra-007":
            self.architecture_version = "veyra-008-hybrid"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Veyra007Config":
        allowed = set(cls.__dataclass_fields__.keys()) - {"head_dim"}
        filtered = {k: v for k, v in raw.items() if k in allowed}
        return cls(**filtered)

    def _is_full_attn_layer(self, layer_idx: int) -> bool:
        if not self.hybrid_linear_attention:
            return True
        return (layer_idx + 1) % max(1, self.full_attn_interval) == 0 or layer_idx == self.num_layers - 1

    def param_estimate(self) -> int:
        """Exact unique trainable parameter count verified against `sum(p.numel() for p in model.parameters())`."""
        emb = self.vocab_size * self.embed_dim
        head = 0 if self.tie_word_embeddings else self.vocab_size * self.embed_dim
        kv_dim = self.num_kv_heads * self.head_dim

        total_layers = 0
        for l_idx in range(self.num_layers):
            if self._is_full_attn_layer(l_idx):
                attn = (
                    self.embed_dim * self.embed_dim
                    + 2 * (self.embed_dim * kv_dim)
                    + self.embed_dim * self.embed_dim
                    + (2 * self.head_dim if self.qk_norm else 0)
                )
            else:
                # GatedDeltaLinearAttention: q, k, v, o (4*D*D) + alpha_proj(D*H) + beta_proj(D*H) + out_norm(D)
                attn = 4 * (self.embed_dim * self.embed_dim) + 2 * (self.embed_dim * self.num_heads) + self.embed_dim

            single_ffn = 3 * self.embed_dim * self.intermediate_dim
            if self.num_routed_experts > 0:
                ffn = (
                    self.num_shared_experts * single_ffn
                    + self.num_routed_experts * single_ffn
                    + self.embed_dim * self.num_routed_experts
                )
            else:
                ffn = single_ffn
            norms = 2 * self.embed_dim
            total_layers += attn + ffn + norms

        final_norm = self.embed_dim
        # MTP lookahead modules: each has norm(D) + proj(2*D -> D, no bias)
        mtp = self.mtp_num_heads * (self.embed_dim + 2 * self.embed_dim * self.embed_dim)
        return emb + total_layers + final_norm + head + mtp

    def active_params_per_token(self) -> int:
        """Exact active parameters per inference token (excluding MTP training-only heads and unrouted MoE experts)."""
        total = self.param_estimate()
        # MTP heads are bypassed at standard 1-token decode unless speculative MTP is requested
        mtp = self.mtp_num_heads * (self.embed_dim + 2 * self.embed_dim * self.embed_dim)
        inactive = mtp
        if self.num_routed_experts > 0:
            single_ffn = 3 * self.embed_dim * self.intermediate_dim
            inactive += self.num_layers * (self.num_routed_experts - self.num_experts_per_tok) * single_ffn
        return total - inactive


class NTKScaledRotaryEmbedding(nn.Module):
    """NTK-aware rotary positional embedding supporting smooth base-theta scaling for extended context windows."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0, ntk_alpha: float = 1.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        scaled_theta = theta * (max(1.0, ntk_alpha) ** (head_dim / max(2, head_dim - 2)))
        inv_freq = 1.0 / (scaled_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        self._max_cached = max(seq_len, self._max_cached)
        t = torch.arange(self._max_cached, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
        if max_pos > self._max_cached:
            self._build_cache(max_pos * 2)
        cos = self.cos_cached[position_ids].unsqueeze(1).to(dtype=q.dtype)
        sin = self.sin_cached[position_ids].unsqueeze(1).to(dtype=q.dtype)
        return (q * cos) + (self._rotate_half(q) * sin), (k * cos) + (self._rotate_half(k) * sin)


class QKNormGroupedQueryAttention(nn.Module):
    """Grouped-Query Attention with per-head QK-RMSNorm for high-LR gradient & logit stability."""

    def __init__(self, config: Veyra007Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.qk_norm = config.qk_norm

        self.q_proj = nn.Linear(config.embed_dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.embed_dim, bias=False)

        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        rotary: NTKScaledRotaryEmbedding,
        position_ids: torch.Tensor,
        kv_cache: Optional[VeyraKVCache] = None,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = rotary(q, k, position_ids)
        if kv_cache is not None:
            k, v = kv_cache.layers[self.layer_idx].update(k, v)

        if self.num_kv_groups > 1:
            k_exp = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_exp = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_exp, v_exp = k, v

        total_len = k_exp.size(2)
        past_len = total_len - seq_len

        if output_attentions:
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), float("-inf"))
            probs = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
            out = torch.matmul(probs, v_exp)
            attn_probs = probs
        else:
            attn_probs = None
            if past_len == 0:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
            elif seq_len == 1:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
            else:
                q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
                mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out), attn_probs


class GatedDeltaLinearAttention(nn.Module):
    """Veyra-008 $O(T \\cdot d_h^2)$ Gated Delta-Rule Recurrent Associative Memory Layer.

    Mathematical recurrence per head $h \\in [1, H]$ with $L_2$-normalized keys $\\hat{k}_t$:
        $S_t = \\alpha_t S_{t-1} + \\beta_t (v_t - S_{t-1} \\hat{k}_t) \\hat{k}_t^\\top$
        $o_t = S_t \\hat{q}_t$
    where $\\alpha_t \\in (0, 1)$ controls exponential memory retention and $\\beta_t \\in (0, 1)$
    performs an exact delta-rule associative key-value update capable of overwriting stale bindings.
    """

    def __init__(self, config: Veyra007Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.k_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.v_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.alpha_proj = nn.Linear(config.embed_dim, self.num_heads, bias=False)
        self.beta_proj = nn.Linear(config.embed_dim, self.num_heads, bias=False)
        self.out_norm = RMSNorm(config.embed_dim, eps=config.norm_eps)
        self.o_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        recurrent_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        q = F.normalize(self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).float(), p=2.0, dim=-1)
        k = F.normalize(self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).float(), p=2.0, dim=-1)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).float()

        alpha = torch.sigmoid(self.alpha_proj(x).float() + 1.5).unsqueeze(-1).unsqueeze(-1)  # (B, T, H, 1, 1)
        beta = torch.sigmoid(self.beta_proj(x).float()).unsqueeze(-1)  # (B, T, H, 1)

        if recurrent_state is None:
            state = torch.zeros(bsz, self.num_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
        else:
            state = recurrent_state.float()

        outputs: List[torch.Tensor] = []
        for t in range(seq_len):
            kt = k[:, t]  # (B, H, D)
            vt = v[:, t]  # (B, H, D)
            qt = q[:, t]  # (B, H, D)
            at = alpha[:, t]  # (B, H, 1, 1)
            bt = beta[:, t]   # (B, H, 1)

            # Retrieve current associative prediction S_{t-1} k_t
            pred_v = torch.einsum("bhij,bhj->bhi", state, kt)
            delta = bt * (vt - pred_v)
            state = at * state + torch.einsum("bhi,bhj->bhij", delta, kt)
            ot = torch.einsum("bhij,bhj->bhi", state, qt)
            outputs.append(ot)

        stacked = torch.stack(outputs, dim=1).to(dtype=x.dtype).reshape(bsz, seq_len, dim)
        return self.o_proj(self.out_norm(stacked)), state


class SharedAndRoutedMoEFFN(nn.Module):
    """DeepSeek-style Shared Experts + Top-$k$ Routed Experts with Router Z-Loss, Balance Loss & Utilization Telemetry."""

    def __init__(self, config: Veyra007Config) -> None:
        super().__init__()
        self.num_shared = config.num_shared_experts
        self.num_routed = config.num_routed_experts
        self.top_k = config.num_experts_per_tok
        self.capacity_factor = config.expert_capacity_factor
        self.balance_coef = config.moe_balance_loss_coef
        self.z_loss_coef = config.moe_z_loss_coef

        self.shared_experts = nn.ModuleList([
            SwiGLUFeedForward(config.embed_dim, config.intermediate_dim, bias=False)
            for _ in range(self.num_shared)
        ])
        self.router = nn.Linear(config.embed_dim, self.num_routed, bias=False)
        self.routed_experts = nn.ModuleList([
            SwiGLUFeedForward(config.embed_dim, config.intermediate_dim, bias=False)
            for _ in range(self.num_routed)
        ])
        self.last_routing_stats: Dict[str, Any] = {}

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        flat_x = x.view(-1, dim)
        n_tokens = flat_x.size(0)

        shared_out = torch.zeros_like(flat_x)
        for s_exp in self.shared_experts:
            shared_out = shared_out + s_exp(flat_x)

        logits = self.router(flat_x).float()  # (N, E)
        # Router Z-Loss (ST-MoE): penalizes large router logsumexp for FP16/BF16 numerical stability
        z_loss = torch.logsumexp(logits, dim=-1).pow(2.0).mean()

        probs = F.softmax(logits, dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(dtype=x.dtype)

        # Switch-style load balancing auxiliary loss
        one_hot = F.one_hot(top_idx, num_classes=self.num_routed).float()  # (N, K, E)
        tokens_per_expert = one_hot.sum(dim=(0, 1))
        frac_dispatched = tokens_per_expert / max(1.0, float(n_tokens * self.top_k))
        mean_prob = probs.mean(dim=0)
        balance_loss = self.num_routed * torch.sum(frac_dispatched * mean_prob)
        aux_loss = self.balance_coef * balance_loss + self.z_loss_coef * z_loss

        # Capacity tracking diagnostic
        capacity_limit = max(1, math.ceil((n_tokens * self.top_k / self.num_routed) * self.capacity_factor))
        overflow_tokens = int((tokens_per_expert - capacity_limit).clamp_min(0).sum().item())
        counts_list = [int(c) for c in tokens_per_expert.detach().cpu().tolist()]
        mean_c = sum(counts_list) / max(1, len(counts_list))
        std_c = (sum((c - mean_c) ** 2 for c in counts_list) / max(1, len(counts_list))) ** 0.5
        self.last_routing_stats = {
            "expert_token_counts": counts_list,
            "active_experts_fraction": round(sum(1 for c in counts_list if c > 0) / max(1, self.num_routed), 4),
            "imbalance_cv": round(std_c / max(1e-6, mean_c), 4),
            "capacity_limit": capacity_limit,
            "would_drop_tokens_at_capacity": overflow_tokens,
            "router_z_loss": round(float(z_loss.detach().item()), 6),
            "balance_loss": round(float(balance_loss.detach().item()), 6),
        }

        routed_out = torch.zeros_like(flat_x)
        for exp_id, expert in enumerate(self.routed_experts):
            token_idx, slot_idx = torch.where(top_idx == exp_id)
            if token_idx.numel() == 0:
                continue
            exp_y = expert(flat_x[token_idx])
            routed_out.index_add_(0, token_idx, exp_y * top_w[token_idx, slot_idx].unsqueeze(-1))

        return (shared_out + routed_out).view(bsz, seq_len, dim), aux_loss


class Veyra007Block(nn.Module):
    def __init__(self, config: Veyra007Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_full_attn = config._is_full_attn_layer(layer_idx)
        self.attn_norm = RMSNorm(config.embed_dim, eps=config.norm_eps)
        if self.is_full_attn:
            self.attn: nn.Module = QKNormGroupedQueryAttention(config, layer_idx=layer_idx)
        else:
            self.attn = GatedDeltaLinearAttention(config, layer_idx=layer_idx)

        self.ffn_norm = RMSNorm(config.embed_dim, eps=config.norm_eps)
        self.is_moe = config.num_routed_experts > 0
        if self.is_moe:
            self.ffn: nn.Module = SharedAndRoutedMoEFFN(config)
        else:
            self.ffn = SwiGLUFeedForward(config.embed_dim, config.intermediate_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rotary: NTKScaledRotaryEmbedding,
        position_ids: torch.Tensor,
        kv_cache: Optional[VeyraKVCache] = None,
        recurrent_states: Optional[Dict[int, torch.Tensor]] = None,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.is_full_attn:
            attn_out, attn_probs = self.attn(
                self.attn_norm(x), rotary, position_ids, kv_cache=kv_cache, output_attentions=output_attentions
            )
        else:
            prev_s = recurrent_states.get(self.layer_idx) if recurrent_states is not None else None
            attn_out, next_s = self.attn(self.attn_norm(x), recurrent_state=prev_s)
            if recurrent_states is not None:
                recurrent_states[self.layer_idx] = next_s
            attn_probs = None

        x = x + attn_out
        normed = self.ffn_norm(x)
        if self.is_moe:
            ffn_out, aux = self.ffn(normed)
        else:
            ffn_out = self.ffn(normed)
            aux = None
        return x + ffn_out, attn_probs, aux


class MultiTokenPredictionModule(nn.Module):
    """Lightweight lookahead module fusing hidden state $h_t$ with future token embedding $e_{t+k}$."""

    def __init__(self, embed_dim: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(embed_dim, eps=norm_eps)
        self.proj = nn.Linear(2 * embed_dim, embed_dim, bias=False)

    def forward(self, prev_hidden: torch.Tensor, next_tok_emb: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([self.norm(prev_hidden), next_tok_emb], dim=-1)
        return self.proj(fused)


class Veyra007ForCausalLM(nn.Module):
    """Unified Veyra-007 (QK-Norm + MTP + Shared/Routed MoE) and Veyra-008 (Hybrid Gated-Delta + GQA) Model."""

    def __init__(self, config: Optional[Veyra007Config] = None) -> None:
        super().__init__()
        self.config = config or Veyra007Config()
        self.architecture_version = self.config.architecture_version

        self.tok_embed = nn.Embedding(self.config.vocab_size, self.config.embed_dim)
        self.rotary_emb = NTKScaledRotaryEmbedding(
            head_dim=self.config.head_dim,
            max_seq_len=max(self.config.context_length * 2, 1024),
            theta=self.config.rope_theta,
            ntk_alpha=self.config.rope_ntk_alpha,
        )
        self.layers = nn.ModuleList([Veyra007Block(self.config, i) for i in range(self.config.num_layers)])
        self.norm_final = RMSNorm(self.config.embed_dim, eps=self.config.norm_eps)
        self.lm_head = nn.Linear(self.config.embed_dim, self.config.vocab_size, bias=False)

        self.mtp_modules = nn.ModuleList([
            MultiTokenPredictionModule(self.config.embed_dim, norm_eps=self.config.norm_eps)
            for _ in range(self.config.mtp_num_heads)
        ])

        self._init_weights()
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embed.weight
        self.param_estimate_ = self.config.param_estimate()

    def _init_weights(self) -> None:
        std = self.config.init_std
        resid_std = std / math.sqrt(2.0 * max(1, self.config.num_layers))
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = resid_std if name.endswith(("o_proj", "down_proj")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def forward(
        self,
        idx: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[VeyraKVCache] = None,
        past_key_values: Optional[VeyraKVCache] = None,
        recurrent_states: Optional[Dict[int, torch.Tensor]] = None,
        use_cache: bool = False,
        return_dict: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Any:
        if kv_cache is None and past_key_values is not None:
            kv_cache = past_key_values
        bsz, seq_len = idx.shape
        past_len = kv_cache.seq_length if kv_cache is not None else 0
        if use_cache and kv_cache is None:
            kv_cache = VeyraKVCache(self.config.num_layers)
        if use_cache and recurrent_states is None and self.config.hybrid_linear_attention:
            recurrent_states = {}

        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_len, device=idx.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)

        x = self.tok_embed(idx)
        hidden_states: Optional[List[torch.Tensor]] = [x] if output_hidden_states else None
        attentions: Optional[List[torch.Tensor]] = [] if output_attentions else None
        aux_total: Optional[torch.Tensor] = None

        for layer in self.layers:
            x, attn_p, aux = layer(
                x,
                self.rotary_emb,
                position_ids,
                kv_cache=kv_cache,
                recurrent_states=recurrent_states,
                output_attentions=output_attentions,
            )
            if hidden_states is not None:
                hidden_states.append(x)
            if attentions is not None and attn_p is not None:
                attentions.append(attn_p)
            if aux is not None:
                aux_total = aux if aux_total is None else (aux_total + aux)

        h_final = self.norm_final(x)
        logits = self.lm_head(h_final)

        if not return_dict:
            return logits
        return VeyraModelOutput(
            logits=logits,
            kv_cache=kv_cache,
            router_aux_loss=aux_total,
            attentions=attentions,
            hidden_states=hidden_states,
        )

    def compute_loss(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Compute primary next-token cross-entropy + Multi-Token Prediction (MTP) lookahead loss + MoE aux loss."""
        x, y = batch
        out: VeyraModelOutput = self.forward(x, return_dict=True, output_hidden_states=True)
        vocab_size = out.logits.size(-1)
        ce_loss = F.cross_entropy(
            out.logits.reshape(-1, vocab_size),
            y.reshape(-1),
            ignore_index=-1,
            reduction="mean",
        )
        total_loss = ce_loss

        # Auxiliary Multi-Token Prediction (predict y[:, k:] from h[:, :-k] fused with tok_embed(x[:, k:]))
        if self.config.mtp_num_heads > 0 and x.size(1) > self.config.mtp_num_heads + 1 and out.hidden_states:
            h_cur = out.hidden_states[-1]
            mtp_losses: List[torch.Tensor] = []
            for k_idx, mtp_mod in enumerate(self.mtp_modules, start=1):
                if x.size(1) <= k_idx:
                    break
                next_emb = self.tok_embed(x[:, k_idx:])
                h_cur = mtp_mod(h_cur[:, :-1, :], next_emb)
                target_future = y[:, k_idx:]
                if torch.any(target_future != -1):
                    mtp_logits = self.lm_head(self.norm_final(h_cur))
                    m_loss = F.cross_entropy(
                        mtp_logits.reshape(-1, vocab_size),
                        target_future.reshape(-1),
                        ignore_index=-1,
                        reduction="mean",
                    )
                    mtp_losses.append(m_loss)
            if mtp_losses:
                total_loss = total_loss + self.config.mtp_loss_weight * (sum(mtp_losses) / len(mtp_losses))

        if out.router_aux_loss is not None:
            total_loss = total_loss + out.router_aux_loss
        return total_loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: Optional[int] = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        if seed is not None:
            torch.manual_seed(seed)
        if idx.size(1) > self.config.context_length:
            idx = idx[:, -self.config.context_length:]

        bsz = idx.size(0)
        finished = torch.zeros(bsz, dtype=torch.bool, device=idx.device)
        kv_cache = VeyraKVCache(self.config.num_layers) if use_cache else None
        recurrent_states: Optional[Dict[int, torch.Tensor]] = {} if (use_cache and self.config.hybrid_linear_attention) else None

        for step in range(max_new_tokens):
            if use_cache and kv_cache is not None and step > 0:
                model_in = idx[:, -1:]
                pos_ids = torch.full((bsz, 1), idx.size(1) - 1, device=idx.device, dtype=torch.long)
            else:
                model_in = idx if use_cache else idx[:, -self.config.context_length:]
                pos_ids = None

            out = self.forward(
                model_in,
                position_ids=pos_ids,
                kv_cache=kv_cache,
                recurrent_states=recurrent_states,
                use_cache=use_cache,
                return_dict=True,
            )
            logits = out.logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                for b in range(bsz):
                    seen = torch.unique(idx[b])
                    s_logits = logits[b, seen]
                    logits[b, seen] = torch.where(s_logits < 0, s_logits * repetition_penalty, s_logits / repetition_penalty)

            if temperature == 0.0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                scaled = logits / max(temperature, 1e-6)
                if top_k is not None and top_k > 0:
                    k_eff = min(top_k, scaled.size(-1))
                    v_min = torch.topk(scaled, k_eff, dim=-1).values[:, -1, None]
                    scaled = scaled.masked_fill(scaled < v_min, float("-inf"))
                if top_p < 1.0:
                    s_logits, s_idx = torch.sort(scaled, descending=True, dim=-1)
                    cum = F.softmax(s_logits, dim=-1).cumsum(dim=-1)
                    rem = cum > top_p
                    rem[..., 1:] = rem[..., :-1].clone()
                    rem[..., 0] = False
                    mask = torch.zeros_like(scaled, dtype=torch.bool).scatter(1, s_idx, rem)
                    scaled = scaled.masked_fill(mask, float("-inf"))
                next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)

            if eos_token_id is not None:
                fill = eos_token_id if pad_token_id is None else pad_token_id
                next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, fill), next_tok)
                finished |= next_tok.squeeze(1).eq(eos_token_id)

            idx = torch.cat([idx, next_tok], dim=1)
            if eos_token_id is not None and torch.all(finished):
                break
        return idx


class NeuralDiagnosticsInspector:
    """Instruments actual forward & backward passes to diagnose activations, gradients, entropy, MoE balance & rank collapse."""

    @staticmethod
    def inspect_live_batch(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Dict[str, Any]:
        was_training = model.training
        model.train()
        model.zero_grad(set_to_none=True)

        out = model(x, return_dict=True, output_attentions=True, output_hidden_states=True)
        loss = model.compute_loss((x, y))
        loss.backward()

        act_stats: List[Dict[str, Any]] = []
        for l_idx, h in enumerate(out.hidden_states or []):
            hf = h.detach().float()
            # Effective rank (Roy & Vetterli, 2007) via SVD singular-value Shannon entropy
            flat = hf.reshape(-1, hf.size(-1))
            svals = torch.linalg.svdvals(flat)
            p_sv = svals / svals.sum().clamp_min(1e-12)
            eff_rank = float(torch.exp(-(p_sv.clamp_min(1e-12) * p_sv.clamp_min(1e-12).log()).sum()).item())
            act_stats.append({
                "stream_index": l_idx,
                "mean": round(float(hf.mean().item()), 5),
                "std": round(float(hf.std().item()), 5),
                "max_abs": round(float(hf.abs().max().item()), 5),
                "effective_rank": round(eff_rank, 3),
                "rank_collapsed": eff_rank < max(2.0, hf.size(-1) * 0.08),
            })

        entropies: List[float] = []
        for att in (out.attentions or []):
            af = att.detach().float().clamp_min(1e-9)
            ent = float(-(af * af.log()).sum(dim=-1).mean().item())
            entropies.append(round(ent, 4))

        grad_by_module: Dict[str, float] = {}
        nan_or_inf = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                gf = param.grad.detach().float()
                if not torch.isfinite(gf).all():
                    nan_or_inf = True
                grad_by_module[name] = round(float(gf.norm().item()), 6)

        moe_layers: List[Dict[str, Any]] = []
        for idx_l, mod in enumerate(getattr(model, "layers", [])):
            ffn = getattr(mod, "ffn", None)
            if hasattr(ffn, "last_routing_stats") and ffn.last_routing_stats:
                moe_layers.append({"layer": idx_l, **ffn.last_routing_stats})

        model.zero_grad(set_to_none=True)
        model.train(was_training)
        return {
            "telemetry_origin": "live_forward_backward_tensors",
            "loss": round(float(loss.detach().item()), 6),
            "numerical_instability_detected": nan_or_inf,
            "representation_collapse_detected": any(s["rank_collapsed"] for s in act_stats),
            "activation_stream": act_stats,
            "attention_entropies": entropies,
            "moe_routing_telemetry": moe_layers,
            "gradient_norms_sample": dict(list(grad_by_module.items())[:12]),
            "total_grad_l2_norm": round(math.sqrt(sum(v * v for v in grad_by_module.values())), 6),
        }

    @classmethod
    def inspect_model(
        cls,
        model: nn.Module,
        x: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        y = targets if targets is not None else x
        return cls.inspect_live_batch(model, x, y)
