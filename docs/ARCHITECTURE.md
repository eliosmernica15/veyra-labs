# Veyra Architecture (`veyra-004`, `veyra-005`, `veyra-006-moe`)

## 1. Versioned Foundation Model Generations

| Generation | Module | Normalization | Positional Encoding | Attention | Feed-Forward | Checkpoint Format |
|---|---|---|---|---|---|---|
| `veyra-000` / `veyra-004` (Legacy Preserved) | `ml/models/transformer.py` (`VeyraPrime`) | Pre-LayerNorm (`bias=True`) | Learned `pos_embed` | Dense MHA (`qkv` fused) | `GELU` 2-layer MLP | `.pt` (verified SHA-256) |
| `veyra-005` (Research Dense) | `ml/models/veyra005.py` (`Veyra005ForCausalLM`) | Pre-`RMSNorm` (FP32 variance) | Rotary (`RoPE`) in Q & K | Grouped-Query Attention (`GQA`) + PyTorch `SDPA` | `SwiGLU` (`gate`, `up`, `down`) | `.safetensors` + `metadata.json` |
| `veyra-006-moe` (Sparse MoE) | `ml/models/veyra005.py` (`SparseMoEFeedForward`) | Pre-`RMSNorm` | Rotary (`RoPE`) in Q & K | `GQA` + `SDPA` | Top-$k$ Router + SwiGLU Experts + Load-Balance Aux Loss | `.safetensors` + `metadata.json` |

All generations load transparently through `ml/models/loader.py::load_any_checkpoint`, which prioritizes Safetensors and `torch.load(..., weights_only=True)` before controlled legacy `.pt` loading and verifies SHA-256 tokenizer bindings.

## 2. Exact Parameter Accounting & Scaling Presets (`ml/models/scaling.py`)

Both `Config.param_estimate()` (`VeyraPrime`) and `Veyra005Config.exact_parameter_count()` compute the exact unique trainable parameter count (accounting for `lm_head.weight = tok_embed.weight` tying), verified in unit tests (`tests/unit/test_veyra005.py`, `tests/unit/test_model.py`).

- **`veyra-005-nano`**: 4 layers, `embed_dim=128`, 4 Q / 2 KV heads, `intermediate_dim=384` (853,120 params at `vocab=512`; CPU-trainable in seconds).
- **`veyra-005-tiny`**: 6 layers, `embed_dim=256`, 8 Q / 2 KV heads, `intermediate_dim=768` (~3.98M params at `vocab=4096`).
- **`veyra-005-small`**: 12 layers, `embed_dim=512`, 8 Q / 4 KV heads, `intermediate_dim=1536` (~39.9M params at `vocab=8192`).
- **`veyra-005-base`**: 16 layers, `embed_dim=768`, 12 Q / 4 KV heads, `intermediate_dim=2048` (~120.6M params at `vocab=16384`).
- **`veyra-006-moe-research`**: 8 layers, `embed_dim=384`, 6 Q / 2 KV heads, 4 SwiGLU experts (Top-2 active per token) + load-balancing auxiliary loss.

## 3. KV-Cache Prefill/Decode Equivalence & Sampling

`VeyraKVCache` separates full-sequence prompt prefill from $O(1)$-query single-token decode while maintaining bit-exact / tolerance-verified greedy equivalence (`test_kv_cache_prefill_decode_matches_uncached_exactly`). Generation supports temperature, top-$k$, nucleus top-$p$, repetition/frequency/presence penalties, EOS/PAD masking, stop sequences, and batched inference.

## 4. Platform Layers

1. **Tokenizer & Corpus Layer**: `ml/tokenizer/schema.py`, `ml/data/filters.py`, `ml/data/corpus_registry.py`
2. **Training & Post-Training Layer**: `ml/training/{hardware,schedulers,experiment_tracker,train_loop}.py`, `ml/instruction_tuning/sft_pipeline.py`
3. **Reasoning & Evaluation Layer**: `ml/reasoning/engine.py`, `ml/evaluation/{evaluate,coding_eval,benchmark_suite}.py`
4. **Intelligence Runtime, Veyra Code & Hybrid RAG**: `agent/core/{memory_layers,orchestrator,veyra_code}.py`, `ml/rag/engine.py`
5. **Multimodal Encoders**: `ml/multimodal/encoders.py` (Vision ViT, Voice STFT/Conformer-lite + VAD, Spatial 3D PointNet + 6-DoF Kinematics)
6. **Serving & 3D Studio**: `services/api/main.py` (FastAPI + SSE + WebSocket) and `apps/studio-3d/` (React + TypeScript + Three.js)
