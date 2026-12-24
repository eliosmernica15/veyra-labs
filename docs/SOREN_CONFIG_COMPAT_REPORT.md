# Soren WP19 — Model Config Backward Compatibility and Checkpoint Architecture Detection

Work package: **WP19 (config compatibility + checkpoint architecture detection)**
Worktree: `C:\Users\Admin\AppData\Local\Temp\opencode\wt-config`
Branch: `feature/soren-wp19-config-compat`
Base commit: `a10cb96` (`fix: remote_runner syntax error and sandbox timeout test race on Linux CI`)
Interpreter: `C:\Users\Admin\AppData\Local\Temp\opencode\soren-venv\Scripts\python`
Environment: `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, Windows 11 (win32), no network in tests.

## Problem

`Config` in `ml/models/transformer.py` had been refactored around an
`architecture` preset and lost the original Veyra Prime fields
(`positional_encoding`, `normalization`, `feed_forward_type`,
`architecture_version`). Checkpoint loaders only knew the V1 `VeyraPrime`
class, so a `VeyraPrimeV2` checkpoint (which stores `arch_version: "veyra-v2"`)
was rebuilt as V1 and failed with mismatched parameter names
(`pos_embed` vs `final_norm`, `attn.qkv` vs `q_proj/k_proj/v_proj`, …).

## What changed

### `ml/models/transformer.py`

- `Config` accepts `positional_encoding` (`rope`/`rotary`/`learned`),
  `normalization` (`rmsnorm`/`layernorm`), `feed_forward_type`
  (`swiglu`/`gelu`) and `architecture_version`, all validated with explicit
  `ValueError`s. `arch_version` is exposed as a read-only alias.
- Defaults restore the original Veyra Prime API (`rope`, `rmsnorm`, `swiglu`),
  while `architecture` still defaults to `legacy` so
  `Config().architecture == "legacy"` is unchanged.
- For `architecture="legacy"` the three component fields select the actual
  block layout (learned vs RoPE positions, LayerNorm vs RMSNorm,
  GELU vs SwiGLU). The `veyra005`/`veyra006` presets are unchanged.
- `CausalSelfAttention` supports optional RoPE and KV caching.
  `VeyraPrime.forward` accepts `past_key_values` positionally and returns
  per-layer presents, and cached logits match full-sequence logits.
- `Config.param_estimate()` now matches the real parameter count exactly for
  every component combination (positional embedding, norm bias, FFN biases,
  tied/untied output head). Verified against real checkpoints below.
- `Config.from_checkpoint()` infers the layout of pre-refactor checkpoints
  from parameter names (`pos_embed` → learned, `attn.rope` → rope,
  `ln1.bias` → layernorm, `ffn.net` → gelu, …).

### `ml/models/loader.py`

- `detect_architecture()` recognizes `arch_version: "veyra-v2"` first, then
  V2 parameter names (`final_norm`, `blocks.*`, `ffn.w1`/`attn_norm`) before
  the Veyra-005/007 heuristics.
- `load_any_checkpoint()` builds `ConfigV2` + `VeyraPrimeV2` for V2
  checkpoints (`.pt` and safetensors), and uses `Config.from_checkpoint()`
  for V1/legacy checkpoints so old layouts are reproduced exactly.
- Veyra-005/006/007/008 dispatch is unchanged.

### `ml/training/checkpoint.py`

- `load_checkpoint()` now loads with `weights_only=True` and an explicit
  allow-list for the inert objects found in legacy checkpoints
  (`pathlib` path classes, `torch.device`). Arbitrary pickled code is never
  executed; `weights_only` safety was not flipped.
- V2 dispatch via `arch_version` or V2 parameter names; V1 path uses
  `Config.from_checkpoint()`.
- `load_checkpoint_state()` is the shared safe loader used by the CLI
  inspector and checkpoint comparison.

### Supporting fixes in the same failure chain

- `ml/evaluation/evaluate.py`: requires a manifested held-out dataset,
  validates split/manifest/document separation, uses a token-weighted
  `evaluate()` helper, validates finite/non-negative loss, reports
  `perplexity_status`, `split`, `supervised_tokens_evaluated` and
  `tokenizer_roundtrip_exact`.
- `ml/evaluation/coherence.py`: tolerates tokenizers without `token_to_id`
  and records per-prompt generation errors (e.g. context overflow) instead of
  aborting the suite.
- `integrations/claude_desktop/inference.py`: incremental text is derived from
  the full decoded prefix (delta only, never retracted) instead of
  `tokenizers.DecodeStream`, whose WordLevel decoder panics after repeated
  tokens in this environment.
- `ml/inference/advanced_chat.py`: accepts both streaming shapes.
- `ml/training/train_loop.py`: checkpoint config loading uses
  `Config.from_checkpoint()`.
- `apps/cli/veyra.py`, `ml/comparison/model_compare.py`: inspect and compare
  checkpoints through the unified safe loader.

## Test results

Command:

```
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'
python -m pytest tests/unit/test_model_v2.py tests/unit/test_evaluation.py `
  tests/integration/test_claude_gateway.py tests/unit/test_model.py `
  tests/unit/test_veyra005.py tests/unit/test_soren_model.py -q
```

| Test file | Before | After |
|---|---|---|
| `tests/unit/test_model_v2.py` | 11 failed | 11 passed |
| `tests/unit/test_evaluation.py` | 9 failed | 9 passed |
| `tests/integration/test_claude_gateway.py` | 5 failed, 7 passed, 2 skipped, 37 errors | 49 passed, 2 skipped |
| `tests/unit/test_model.py` | 7 passed | 7 passed |
| `tests/unit/test_veyra005.py` | 5 passed | 5 passed |
| `tests/unit/test_soren_model.py` | 5 passed | 5 passed |
| **Combined** | **25 failed, 24 passed, 2 skipped, 37 errors** | **86 passed, 2 skipped** |

No test was deleted, skipped or weakened. The two skips are pre-existing
optional tests (missing local `veyra010_v2_smoke` weights / optional
`anthropic` SDK).

### Extra verification

- `tests/test_genesis_suite.py`: 13 passed (loader Veyra-007 safetensors path).
- `tests/unit/test_soren_train_smoke.py`, `tests/unit/test_veyra006.py`,
  `tests/unit/test_advanced_reasoning.py`, `tests/unit/test_top_tier_capabilities.py`:
  all pass.
- `tests/unit/test_ascend6_checkpoint_safety.py` + `tests/unit/test_cli.py`:
  6 passed (2 previously failing checkpoint-safety tests now pass).
- `tests/unit/test_ascend5_model_v2.py`: 12 passed, 1 failed
  (`dpo_loss` signature drift, unrelated to config/checkpoint loading).

### Real checkpoint compatibility

| Checkpoint | Detected layout | Params | `param_estimate()` |
|---|---|---|---|
| `checkpoints/checkpoint_final.pt` | learned / layernorm / gelu | 564,352 | 564,352 (exact) |
| `checkpoints/veyra009_chat_v2.pt` | rope / rmsnorm / swiglu | 4,682,496 | 4,682,496 (exact) |

Both load through `ml.training.checkpoint.load_checkpoint` and
`ml.models.loader.load_any_checkpoint`, and the gateway serves
`checkpoints/checkpoint_final.pt` in `test_real_local_checkpoint_when_present`.
No checkpoint weights were modified.

## Known remaining failures outside this work package

- `tests/unit/test_ascend5_model_v2.py::test_dpo_loss_decreases_on_preferred`:
  the test calls the old six-argument `dpo_loss()`; the current function takes
  three. Post-training API drift, not config/checkpoint compatibility.
- `tests/unit/test_training_validation.py` (6) and
  `tests/unit/test_cloud_readiness.py::test_checkpoint_resume_on_cpu`:
  datasets are written with `torch.save` but `train_loop._read_dataset` uses
  `pickle.load`, plus training metadata assertions. Pre-existing data-format
  drift in the training work package.
