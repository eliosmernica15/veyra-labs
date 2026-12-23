# ADR-0002: Native Soren architecture

**Status:** accepted
**Date:** 2026-12-23

## Context

`ml/models/veyra007_008.py` already implements a decoder-only transformer with RoPE, RMSNorm, SwiGLU, GQA, QK normalization, multi-token prediction (MTP) heads, optional shared/routed MoE and optional Gated-Delta hybrid linear attention, plus exact parameter accounting (`param_estimate`, `active_params_per_token`) that is verified against instantiated models.

## Decision

- Soren starts as a **native Veyra-007-derived architecture**: `ml/models/soren.py` builds configs and models from `Veyra007Config` / `Veyra007ForCausalLM`. No architecture code is forked or copied; the existing implementation is the single source of truth.
- First configuration: **Soren-125M** (D=768, L=12, H=12, KV=4, FFN=2816, vocab 32768, ctx 2048, MTP=2, tied embeddings). Verified exact count: **124,278,528** parameters (121,917,696 active per token).
- Future sizing spec: **Soren-3B** (D=2048, L=48, H=16, KV=4, FFN=8192, ctx 8192, MTP=2, tied). Verified estimate: **3,003,336,704** parameters. The 3B model is a sizing spec only until 125M gates pass and compute is approved.
- MoE and hybrid variants are separate configurations with their own measured counts; they are never labelled with a dense model's count.
- Any change to the parameter formula requires updating the exact-count tests and this ADR.

## Consequences

- Soren inherits the Veyra-007 checkpoint format, loader compatibility and diagnostics.
- Legacy Veyra checkpoints stay untouched and loadable through `ml/models/loader.py`.
