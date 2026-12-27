# Soren large-model integration (WP47)

**Date:** 2026-12-27

## The honest transfer rules

A large third-party model's intelligence reaches Soren only through:

1. **Distillation** ΓÇö the teacher's *outputs* (with provenance) become training data.
2. **Routing** ΓÇö the teacher runs behind its own endpoint; Soren discloses the route.

Weights are **never** merged, averaged, transplanted or relabelled. Different
architectures/tokenizers make weight surgery invalid, and the master plan forbids it.

## Candidates

| Model | Size | License (claimed) | Runnable where | Status |
|---|---|---|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 763B total, FP8, 510 GB, 48 shards, custom `deepseek_v41` arch, 1M ctx | MIT | Multi-GPU FP8 deployment or HF Inference Providers only | catalogued, pinned `1589ebaad349ΓÇª8522`, **unverified** |
| `Qwen/Qwen3-0.6B` | 0.6B | Apache-2.0 (card) | local smoke / free CPU | pinned smoke revision, unverified |
| `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B-Instruct-2507` | 1.7B / 4B | Apache-2.0 (card) | local quantized / single GPU | unpinned until fetched + reviewed |

Every entry starts `license_verified=False`, `rights_review="pending"`. Only a
recorded human review changes that; the code never upgrades it.

## Serving DeepSeek-V4.1-Flash-1214 (what it would take)

- ~763 GB of FP8 weights ΓåÆ ≥8Γù80 GB-class GPUs (capacity estimator:
  `ml/serving/capacity.py`), i.e. tens of dollars per hour at list prices
  (A100-large ≈ $2.50/hr each) ΓÇö or HF Inference Providers pay-per-token.
- Custom `deepseek_v41` architecture + reference `encoding/` implementation:
  **not executed here**. `ml/foundation/deepseek_encoding_notes.py` records
  factual special-token strings for a future *reviewed* adapter only.
- `trust_remote_code=False` remains mandatory everywhere.

## Current state

`RemoteSpecialistBackend` (OpenAI-compatible HTTP, env-configured endpoint)
refuses cleanly until `SOREN_SPECIALIST_BASE_URL` + model are set. No endpoint
is configured and none was called. No weights were downloaded.
