# GENESIS-2: Veyra-007 & Veyra-008 Foundation Architectures & Live Neural Telemetry

## 1. Architectural Lineage (`ml/models/veyra007_008.py`)

| Architecture Version | Attention Mechanism | FFN / MoE Topology | Auxiliary Training Head | Exact Param Formula Verified |
|---|---|---|---|---|
| `veyra-005` | RoPE + GQA (SDPA) | Dense SwiGLU | Next-token CE only | Yes |
| `veyra-006-moe` | RoPE + GQA | Unshared Top-$k$ Sparse MoE | Switch balance loss | Yes |
| **`veyra-007`** | **Per-Head QK-RMSNorm + NTK-Scaled RoPE + GQA** | **Dense SwiGLU + Depth-Scaled Init ($\sigma / \sqrt{2L}$)** | **Multi-Token Prediction (`mtp_num_heads >= 1`)** | **Yes (`820,736` trained)** |
| **`veyra-007-moe`** | **Per-Head QK-RMSNorm + NTK-Scaled RoPE + GQA** | **Always-On Shared SwiGLU Expert + Top-$k$ Routed Experts** | **MTP + Router Z-Loss + Balance Loss** | **Yes (`1,560,064` total / `1,002,624` active)** |
| **`veyra-008-hybrid`** | **Interleaved Gated Delta-Rule Linear Memory ($O(T d_h^2)$) + Periodic Full GQA** | **SwiGLU / Shared+Routed MoE** | **MTP + Constant-State Recurrent Cache** | **Yes** |

## 2. Key Mathematical Mechanisms
- **QK-RMSNorm**: Normalizes per-head queries $q$ and keys $k$ prior to rotary rotation, bounding attention pre-softmax logits and preventing high-LR gradient spikes.
- **DeepSeek-Style Shared + Routed MoE (`SharedAndRoutedMoEFFN`)**: Isolates common syntactic/arithmetic knowledge in `num_shared_experts` always-active experts while routing specialized tokens to `num_experts_per_tok` out of `num_routed_experts`, stabilized by Router Z-Loss $\mathcal{L}_z = \frac{1}{BT}\sum (\log \sum_e e^{z_e})^2$ and Switch load-balancing loss, while logging live capacity-overflow counts and expert utilization CV.
- **Multi-Token Prediction (`MultiTokenPredictionModule`)**: Predicts future tokens $t+2 \dots t+1+K$ from chained RMSNorm-gated projections sharing the tied `lm_head` matrix during training, densifying hidden-state supervision with zero inference parameter overhead when bypassed.
- **Gated Delta-Rule Linear Attention (`Veyra-008`)**: Maintains fast-weight matrix state $S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top \in \mathbb{R}^{d_h \times d_h}$ with $O(1)$ memory per token in long contexts, anchored every `full_attn_interval` layers by exact GQA attention.

## 3. Live Neural Diagnostics (`NeuralDiagnosticsInspector`)
Verified on live forward/backward tensors (`runs/genesis_frontier_benchmark.json`):
- **Effective Rank (Roy & Vetterli SVD entropy)**: `veyra-007-dense` maintains non-collapsed effective ranks `[44.9 -> 32.2 -> 28.1 -> 26.8]` across layers (`representation_collapse_detected = False`).
- **Numerical Health**: `numerical_instability_detected = False` across all trained Dense, MoE, and Hybrid runs.
- **MoE Routing Telemetry**: Reports exact `expert_token_counts`, `active_experts_fraction = 1.0`, `imbalance_cv`, `would_drop_tokens_at_capacity`, and `router_z_loss` per layer.
