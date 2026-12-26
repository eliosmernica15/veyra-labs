# Soren-MoE-350M CPU Smoke Report (WP42)

Label: **CPU synthetic smoke - not pretraining, not a quality claim**

Status: **REFUSED by the memory preflight - the full-size run did not execute.**
Single attempt, 2026-12-26, on the smoke machine below. No model was built, no
step was trained, and no checkpoint was written. This document records the
exact refusal instead of a throughput number.

## What was attempted

- Model: the real Soren-MoE-350M from `ml.models.soren.build_soren_moe_350m`
  (`veyra-007-moe`, 349,075,200 parameters, 144,994,560 active per token,
  1 shared + 8 routed experts, top-2) - the same construction pattern as the
  WP26 Soren-125M smoke (`scripts/soren_125m_cpu_smoke.py`).
- Plan: 2 optimizer steps, batch size 1, sequence length 32 (the smallest
  shape requested), deterministic synthetic random-token batches, AdamW via
  the `ml.training.train_loop` primitives, safetensors checkpoint + reload
  verification through `ml.models.loader`.
- Machine: AMD64, 8 physical cores / 16 threads, 14,181.4 MB RAM total, CPU
  only, 2 torch threads (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`),
  torch 2.14.1+cpu, Python 3.11.9, CUDA unavailable.

Command (from the repository root of the worktree):

```powershell
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'
python scripts/soren_moe350_cpu_smoke.py --steps 2 --batch-size 1 --seq-len 32 `
    --output-dir C:\Users\Admin\AppData\Local\Temp\opencode\soren-wp42-moe-smoke
```

Exit code: **2** (memory-preflight refusal, before any allocation).

## Measured JSON (exact output of the single attempt)

```json
{
  "label": "CPU synthetic smoke - not pretraining, not a quality claim",
  "model": {
    "name": "Soren-MoE-350M",
    "architecture_version": "veyra-007-moe",
    "parameter_count": 349075200,
    "active_parameters_per_token": 144994560,
    "num_shared_experts": 1,
    "num_routed_experts": 8,
    "num_experts_per_tok": 2
  },
  "plan": {
    "steps": 2,
    "batch_size": 1,
    "seq_len": 32,
    "seed": 1234,
    "lr": 0.0001,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "tokens_per_step": 32,
    "total_tokens": 64
  },
  "environment": {
    "platform": "Windows-10-10.0.26300-SP0",
    "machine": "AMD64",
    "cpu": "AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD",
    "cpu_physical_cores": 8,
    "cpu_logical_threads": 16,
    "ram_total_mb": 14181.4,
    "ram_available_mb": 2090.9,
    "disk_free_mb": 20720.9,
    "torch_version": "2.14.1+cpu",
    "python_version": "3.11.9",
    "torch_threads": 2,
    "omp_num_threads": "2",
    "mkl_num_threads": "2",
    "cuda_available": false
  },
  "mode": "run",
  "memory_preflight": {
    "estimated_need_mb": 5732.8,
    "available_mb": 2090.9,
    "would_refuse": true,
    "refused": true
  },
  "error": "Refusing to run: estimated need 5733 MB > available RAM 2091 MB. Close other processes or lower --batch-size/--seq-len; the Soren-MoE-350M architecture itself is never shrunk.",
  "training": null,
  "checkpoint": null
}
```

The output directory was never created, confirming the refusal happened
before any checkpoint write.

## Why it refused (estimate breakdown, seq 32 / batch 1 / fp32)

From `ml.models.scaling.estimate_memory_profile` on the exact
`SOREN_MOE_350M_CONFIG` plus the script's 384 MB runtime-overhead floor
(same gate as WP26):

| Component | MB |
|---|---:|
| Model weights (349,075,200 x 4 B) | 1,331.6 |
| Gradients (fp32) | 1,331.6 |
| AdamW moments (2 x fp32) | 2,663.2 |
| Activations (batch 1, seq 32, incl. logits) | 22.4 |
| Scaling-model total | 5,348.8 |
| Runtime overhead floor | 384.0 |
| **Estimated need** | **5,732.8** |
| Available RAM at run time | 2,090.9 |

Available RAM on this machine was 2,435 MB at the pre-check and 2,091 MB at
the run (other processes resident; not killed or disturbed for this smoke).
Disk was **not** a blocker: 20,720.9 MB free, above the ~1.4 GB a
weights-only safetensors checkpoint needs. A large pagefile exists on this
machine, but the WP26 gate deliberately compares *available RAM* with the
need and refuses rather than paging a 5.7 GB working set through swap or
silently shrinking the architecture. To execute the run unchanged, the
machine needs roughly **5.8 GB of available RAM** (close other processes
first); the script needs no code change for that.

## What this proves

- The exact MoE-350M plan resolves from `soren_moe_350m_config()` with no
  weight allocation: 349,075,200 total / 144,994,560 active parameters
  (asserted by `--dry-run` in the unit tests).
- The memory preflight works as designed on the real machine: it computed
  the 5,732.8 MB need, compared it with 2,090.9 MB available, refused with
  exit code 2, and allocated/changed nothing.
- On a scaled-down twin with identical MoE ratios (1 shared + 8 routed,
  top-2, same loss coefficients, MTP=2), the unit tests prove the rest of
  the pipeline mechanics: deterministic synthetic batches, expert telemetry
  read from the model's existing per-layer `last_routing_stats`
  (expert token counts summing to tokens x top-k, imbalance CV, capacity,
  router z-loss/balance loss), and a safetensors checkpoint written by the
  smoke script that reloads through `ml.models.loader` with parameter
  count and eval loss verified (delta 0 within 1e-5). See Tests below.
  These twin results are mechanism evidence only - they are **not** a
  350M measurement.

## What this does not prove

- **No full-size training step ran.** A real MoE-350M forward/backward,
  gradient clipping and AdamW step on CPU remain unexecuted at this size,
  so there is **no measured tokens/sec, wall time or peak RSS** for the
  350M model in this report - any such number would be invented.
- **No full-size checkpoint round-trip.** The safetensors save/reload and
  loss-delta verification are proven on the tiny twin only, not on a
  1.4 GB 350M checkpoint.
- **No full-size expert telemetry values.** The model *does* expose routing
  telemetry without code changes (`model.layers[i].ffn.last_routing_stats`,
  populated by `SharedAndRoutedMoEFFN` during forward; the smoke script
  snapshots it per step when a run executes), but no 350M values were
  recorded because no 350M forward ran. Raw router probabilities remain
  not exposed by `compute_loss`.
- **No quality, learning or pretraining claim** (label above): even a
  successful run would be 2 steps on random synthetic tokens.
- **No GPU throughput measurement or scaling claim** is made.

## How to run it when RAM allows

Close other processes until at least ~5.8 GB RAM is available, then run the
command above unchanged. On success the script prints the full JSON
(`training` with losses/step times/tokens-per-second/peak RSS via psutil
`peak_wset` and per-step `expert_telemetry_by_step`, plus `checkpoint` with
the safetensors size and reload verification). Do not overwrite an existing
checkpoint: use a fresh `--output-dir` per attempt.

## Tests

```powershell
python -m pytest tests/unit/test_soren_moe350_smoke.py -q
# 8 passed in 16.31s

python -m pytest tests/unit/test_soren_moe350_smoke.py tests/unit/test_soren_moe350.py -q
# 18 passed in 22.90s
```

`tests/unit/test_soren_moe350_smoke.py` never builds the 350M model: it
covers the memory-preflight refusal/pass paths, estimate growth, exact
dry-run resolution (349,075,200 / 144,994,560 at steps 2, batch 1, seq 32),
deterministic batches, tiny-twin expert telemetry (exposed for MoE,
not-exposed for a dense twin), and a tiny-twin safetensors reload check.

## Implementation notes

- `scripts/soren_moe350_cpu_smoke.py` - the smoke CLI (`--steps`,
  `--batch-size`, `--seq-len`, `--output-dir`, `--dry-run`, plus
  seed/LR/clip/threads), mirroring `scripts/soren_125m_cpu_smoke.py`;
  differs by using `build_soren_moe_350m`, seq-len default 32, a safetensors
  checkpoint via `ml.models.loader.save_safetensors_checkpoint`, exact
  parameter-count assertions, and per-step expert-telemetry snapshots.
  Gradients are cleared before the reload check so reload peak fits inside
  the training estimate. No model code was modified.
- `tests/unit/test_soren_moe350_smoke.py` - fast helper tests (tiny twin).
- No checkpoint files are committed; the refused attempt created none.
