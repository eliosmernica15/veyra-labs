# Soren free training loop (WP46)

**Date:** 2026-12-27

## How it works

`scripts/free_remote_train.py` now supports `--resume-from soren-125m-v0.1`:
it downloads manifest+weights+tokenizer from the private HF model repo,
verifies every SHA-256 against the manifest, warm-starts the weights (and
the optimizer state from `optimizer.pt` when present), and continues to
`--target-steps` cumulative steps. Each run writes `training_history.json`
and the updated `metadata.json` (cumulative steps, final loss) back to the
same HF subdir. `scripts/free_training_loop.py` dispatches and watches runs
(dry-run by default).

Resume safety: the retrained tokenizer must hash-match the checkpoint's
recorded tokenizer, otherwise training refuses (embedding mismatch would
silently corrupt weights). The corpus and vocab are deterministic, so a
resume on the same commit reproduces the same tokenizer.

## Free-minutes math

Public repos: 2,000 GitHub-hosted minutes/month. WP45 baseline: 60 steps ≈
53 s training wall inside a 1m36s job. A 300-step resume run is on the order
of 10ΓÇô20 minutes including setup ΓÇö roughly 100+ such runs/years within quota.
Actuals are in each run's log; check Actions usage before chaining many runs.

## Honest expectations

Loss going down on 2.88 MB of repo text proves the loop, not capability.
Even at 300+ steps the model remains data-starved (see
`SOREN_CPU_SMOKE_REPORT.md` and the live test: greedy decoding still emits
underscores at 60 steps). Capability requires the licensed corpus scale-up
(WP49) and GPU pretraining ΓÇö both owner-gated, neither faked here.
