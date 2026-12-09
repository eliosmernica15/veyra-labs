# Veyra-005 Architecture

Status: IMPLEMENTED — VERSIONED — PRESERVES LEGACY LOAD PATH

## Purpose

Ship a modern decoder-only stack for coherent-chat research while keeping Veyra-000…004 checkpoints loadable via `architecture: legacy`.

## Canonical full config

| Field | Value |
|-------|-------|
| architecture | `veyra005` |
| vocab_size | 4096 (tokenizer_veyra004.json) |
| embed_dim | 1024 |
| num_layers | 12 |
| num_heads | 16 |
| num_kv_heads | 4 (GQA) |
| hidden_dim | 2816 (SwiGLU) |
| context_length | 2048 |
| dropout | 0.1 |
| positional | RoPE (wired into Q/K) |
| norm | RMSNorm |
| FFN | SwiGLU |
| weight tying | `lm_head.weight = tok_embed.weight` after init (no re-init bug) |
| generate | KV cache enabled for veyra005 |

Config file: `ml/configs/veyra005.yaml`

## Legacy path (Veyra-000…004)

| Field | Value |
|-------|-------|
| architecture | `legacy` (default when checkpoint omits the field) |
| positional | learnable `pos_embed` |
| norm | LayerNorm |
| FFN | GELU |
| attention | full MHA, no RoPE, no KV cache |

## Verify param count

```python
from ml.models.transformer import Config, VeyraPrime, count_parameters
cfg = Config(
    vocab_size=4096, context_length=2048, embed_dim=1024,
    num_layers=12, num_heads=16, hidden_dim=2816,
    architecture="veyra005", num_kv_heads=4,
)
model = VeyraPrime(cfg)
print(count_parameters(model), cfg.param_estimate())
```

## Preservation

- Never overwrite `checkpoints/veyra004_*` or earlier trees.
- New runs write under `checkpoints/veyra005_*`.
- `AGENT_AUTONOMOUS_EXECUTION` remains False.
