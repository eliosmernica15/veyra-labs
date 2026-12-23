# Soren-125M CPU Smoke Report (WP26)

Label: **CPU synthetic smoke - not pretraining, not a quality claim**

Status: measured on real hardware, single run, 2026-12-23.

## What was run

- Model: the real Soren-125M built by `ml.models.soren.build_soren_125m`
  (Veyra-007 architecture, 124,278,528 parameters, 121,917,696 active per token).
- Data: deterministic synthetic random token batches (`torch.Generator` seed
  1234 + step), targets are the input shifted by one. No real dataset exists yet.
- Compute path: the training primitives from `ml.training.train_loop`
  (`compute_loss`, `backward`, `clip_grad_norm_`, `AdamW`), 2 optimizer steps,
  batch size 1, sequence length 64.
- Machine: AMD Ryzen 7 5700U (8C/16T), 13.8 GiB RAM, CPU only, 2 torch threads
  (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`), torch 2.14.1+cpu, Python 3.11.9.

Command (from the repository root of the worktree):

```powershell
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'
python scripts/soren_125m_cpu_smoke.py --steps 2 --batch-size 1 --seq-len 64 `
    --output-dir C:\Users\Admin\AppData\Local\Temp\opencode\soren-wp26-smoke-final
```

The script refuses to overwrite an existing checkpoint; use a fresh output
directory for a rerun.

## Measured JSON

```json
{
  "label": "CPU synthetic smoke - not pretraining, not a quality claim",
  "model": {
    "name": "Soren-125M",
    "architecture_version": "veyra-007",
    "parameter_count": 124278528,
    "active_parameters_per_token": 121917696
  },
  "plan": {
    "steps": 2,
    "batch_size": 1,
    "seq_len": 64,
    "seed": 1234,
    "lr": 0.0001,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "tokens_per_step": 64,
    "total_tokens": 128
  },
  "environment": {
    "platform": "Windows-10-10.0.26300-SP0",
    "machine": "AMD64",
    "cpu": "AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD",
    "cpu_physical_cores": 8,
    "cpu_logical_threads": 16,
    "ram_total_mb": 14181.4,
    "ram_available_mb": 3364.1,
    "torch_version": "2.14.1+cpu",
    "python_version": "3.11.9",
    "torch_threads": 2,
    "omp_num_threads": "2",
    "mkl_num_threads": "2",
    "cuda_available": false
  },
  "mode": "run",
  "memory_preflight": {
    "estimated_need_mb": 2343.8,
    "available_mb": 3364.1,
    "would_refuse": false,
    "refused": false
  },
  "training": {
    "losses": [
      13.166767120361328,
      13.363468170166016
    ],
    "grad_norms": [
      52.861549377441406,
      51.3276481628418
    ],
    "step_time_s": [
      4.0661,
      4.3845
    ],
    "train_wall_time_s": 8.4506,
    "tokens": 128,
    "tokens_per_second": 15.15,
    "sampled_rss_max_mb": 2265.4,
    "peak_rss_mb": 2456.7,
    "peak_rss_source": "psutil peak_wset"
  },
  "checkpoint": {
    "path": "C:\\Users\\Admin\\AppData\\Local\\Temp\\opencode\\soren-wp26-smoke-final\\soren_125m_cpu_smoke.pt",
    "size_mb": 474.1,
    "reload_verification": {
      "verified": true,
      "parameter_count": 124278528,
      "config_parameter_count": 124278528,
      "expected_parameter_count": 124278528,
      "eval_loss_expected": 11.700377,
      "eval_loss_reloaded": 11.700377,
      "eval_loss_delta": 0.0,
      "tolerance": 1e-05
    }
  },
  "timing": {
    "total_wall_time_s": 21.58,
    "train_wall_time_s": 8.4506,
    "checkpoint_and_reload_excluded_from_tokens_per_second": true
  },
  "peak_rss_mb": 2456.7,
  "peak_rss_source": "psutil peak_wset",
  "notes": [
    "CPU synthetic smoke - not pretraining, not a quality claim",
    "Synthetic random tokens only: losses are pipeline evidence, not learning or quality evidence.",
    "The checkpoint stores model weights (not optimizer state) to fit the smoke machine's disk budget."
  ]
}
```

An earlier identical run of the same settings measured 13.08 tokens/s and
2,456.3 MB peak RSS. The 13-15 tokens/s spread is run-to-run variance from
machine load; treat ~15 tokens/s as the observed order of magnitude, not a
precise benchmark.

## What this proves

- The full-size 125M Soren model builds on CPU with exactly 124,278,528
  parameters, and a real forward pass, backward pass, gradient clipping and
  AdamW step run at that size without error.
- Memory fits on this machine: the preflight estimated 2,343.8 MB and the
  measured process peak was 2,456.7 MB (`psutil peak_wset`) against 3,364.1 MB
  available at start and 13.8 GiB total. The estimate was ~5% below the measured
  peak, so the gate is close to the real requirement rather than generous.
- A 474.1 MB weights-only checkpoint written by the script reloads through
  `ml.models.loader.load_any_checkpoint`, rebuilds the same 124,278,528-parameter
  model, and reproduces the recorded evaluation loss exactly
  (delta 0.0, tolerance 1e-5).
- Deterministic synthetic batches make the loss value reproducible across runs
  with the same seed.

## What this does not prove

- **No quality or learning claim.** The data is random synthetic tokens and the
  run is 2 steps; the losses (13.17 -> 13.36) only show the pipeline executes.
- **Not pretraining.** No real dataset, tokenizer, validation split, scheduler,
  resume or early stopping is exercised.
- **Not a GPU measurement.** There is no GPU in this environment; see the rough
  scaling note below.
- **Not a full `train()` run.** `train()` needs a dataset/tokenizer and writes
  model + optimizer state (~1.4 GB per checkpoint); the smoke machine had under
  1.5 GB free disk at first attempt (the checkpoint write failed, the pip cache
  was purged, and the rerun succeeded with ~6 GB free). The script therefore uses
  the same training primitives and saves weights only, so optimizer-state
  persistence and resume are untested at 125M.
- Single run, single machine, two threads: throughput varies with load, thread
  count and memory pressure.

## Explicitly-derived rough GPU scaling note (assumption, not measurement)

Training compute is roughly `6 * N` FLOPs per token for a dense model:
`6 * 124,278,528 = 745,671,168` FLOPs/token (~0.746 GFLOP/token). At the measured
15.15 tokens/sec the CPU sustains ~11.30 GFLOP/s.

Any GPU number is pure arithmetic on an *assumed* effective throughput, not a
measurement here: `tokens/s ≈ 15.15 * (effective GPU FLOP/s / 11.30e9)`. For
example, assuming an effective 50 TFLOP/s would give ~67,000 tokens/s, and
100 TFLOP/s ~134,000 tokens/s. Those assumptions (and any MFU claim behind them)
are unverified on this machine; do not quote them as Soren GPU throughput.

## Tests

```powershell
python -m pytest tests/unit/test_soren_125m_cpu_smoke.py -q
# 6 passed in 8.06s

python -m pytest tests/unit/test_soren_model.py tests/unit/test_soren_scaling.py `
    tests/unit/test_soren_train_smoke.py tests/unit/test_soren_125m_cpu_smoke.py -q
# 22 passed in 45.25s
```

`tests/unit/test_soren_125m_cpu_smoke.py` never builds the 125M model: it covers
the memory-preflight refusal, the summary schema, deterministic batch
generation, a tiny-model checkpoint reload check, and that `--dry-run` resolves
the 125M plan to exactly 124,278,528 parameters without training.

## Implementation notes

- `scripts/soren_125m_cpu_smoke.py` - the smoke CLI (`--steps`, `--batch-size`,
  `--seq-len`, `--output-dir`, `--dry-run`, plus seed/LR/clip/threads).
- `tests/unit/test_soren_125m_cpu_smoke.py` - fast helper tests (tiny config).
- `ml/models/soren.py` - added the public `soren_125m_config()` accessor so the
  dry-run and the memory preflight can resolve the 125M architecture without
  allocating 474 MB of weights; `build_soren_125m()` now uses it.
