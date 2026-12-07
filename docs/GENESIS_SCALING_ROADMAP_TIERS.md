# GENESIS-14F: Tier B / Tier C Scaling Roadmap (Readiness Without False Claims)

## 1. Current Verified Execution Tier: Tier A ($0 Local CPU)
All trained checkpoints in `checkpoints/veyra007_genesis_v1/` (`820K` Dense and `1.56M` Shared+Routed MoE) were genuinely executed, verified, and benchmarked on local Tier A CPU (`2` logical Xeon threads, `3.9 GB` RAM, `$0` external spend).

## 2. Tier B (Single Free/Authorized 16–24 GB GPU, e.g., T4 / L4 / A10G) — Ready Configurations
Using the already-implemented BF16/FP16 mixed-precision + gradient checkpointing + SDPA FlashAttention paths in `ml/training/train_loop.py` and `GENESIS_PRESET_CONFIGS`:
- **Target Dense Model**: `Veyra-007-125M` (`embed_dim=768, num_layers=12, num_heads=12, num_kv_heads=4, intermediate_dim=2048, context_length=2048, vocab_size=32768, mtp_num_heads=2`).
  - Analytical BF16 Training Footprint (`batch=8`, grad checkpointing): `~3.8 GB` VRAM.
  - Chinchilla-Optimal Token Budget: `~2.5B` rights-verified tokens (`Python/TS/Rust/Math/ArXiv CC-BY`).
- **Target Sparse MoE Model**: `Veyra-007-MoE-350M-A110M` (`1` shared + `8` routed experts, Top-`2`, `110M` active/token).

## 3. Tier C (Multi-Node / High-VRAM Cluster — Documented Research Spec Only)
- **Target Hybrid Long-Context Model**: `Veyra-008-Hybrid-3B` (`context_length = 65,536`, `24` Gated Delta-Rule Linear layers interleaved with `8` NTK-RoPE GQA anchor layers + Triton chunkwise parallel delta-rule kernel to replace Python recurrent loop).
- **Status**: *Documented specification & verified micro-architecture (`veyra-008-hybrid` tested at `4` layers on CPU); multi-billion-parameter training NOT executed due to $0 CPU hardware boundary.*
