# WP31 - training / validation expectation compatibility report

**Date:** 2026-12-24
**Branch:** `feature/soren-wp31-validation-compat`

## Scope

Reconcile stale expectations in `tests/unit/test_training_validation.py` and the
post-training benchmark fixture with current production behaviour, without weakening
safety checks, changing scheduler math, or removing/skipping tests.

## Production changes

- `ml/training/train_loop.py`
  - `_checkpoint_state` now records `"lr_schedule"` on every saved checkpoint:
    `"warmup_cosine"` when `WarmupCosineScheduler` is active (i.e. `architecture_config`
    runs or resumed checkpoints carrying a `total_steps` scheduler state), and
    `"cosine_warmup_lambda"` for the legacy `LambdaLR` warmup/cosine path. Checkpoints
    are now self-describing about which schedule produced `scheduler_state_dict`.
  - Non-finite training loss, non-finite gradient norm, and non-finite validation loss
    aborts now raise `FloatingPointError` (subclass of `ArithmeticError`) with messages
    containing `Nonfinite training loss`, `Nonfinite gradient`, or
    `Nonfinite validation loss`. `_abort_nonfinite` preserves the existing
    `checkpoint_last_good.pt` behaviour (created only when a prior good step exists).
    A finite loss with NaN/Inf gradients is now detected right after gradient clipping,
    before `optimizer.step()`, so gradient corruption cannot silently update weights.
  - `_validate_checkpoint_tokenizer` is now called for every training mode (scratch,
    `model_path`, `resume_from`, `architecture_config`), not only checkpoint-backed runs.
    The dataset-tokenizer mismatch message now reads
    `"Training dataset tokenizer fingerprint does not match the tokenizer file"`,
    still rejecting the mismatch before any output files are created.
- `ml/data/corpus_registry.py`, `ml/instruction_tuning/sft_pipeline.py`,
  `scripts/run_genesis_pipeline.py`
  - `ingest_domain_corpus` now writes each split with `ml.data.serialization.save_dataset`
    (weights-only `.pt`) instead of `pickle.dump` legacy `.pkl`, and computes
    `manifest_sha256` per split from `(corpus_id, split, tokenizer_sha256, document hashes)`.
    Previously all three splits hashed only `corpus_id` and shared one manifest, which
    made the held-out test split trip the anti-contamination guard
    `"Evaluation dataset uses the same manifest as training data"` in
    `ml/evaluation/evaluate.py`.
  - `build_mixture_dataset`, `prepare_multiturn_sft_dataset`, `run_sft_experiment`, and
    the genesis pipeline's merged split I/O now use `load_dataset` / `save_dataset`
    consistently with the safe loader policy.
  - The anti-contamination guard in `ml/evaluation/evaluate.py` was **not** weakened:
    reusing the same split as evaluation still fails, and document overlap detection is intact.

## Test results (pinned venv, Windows, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`)

Command:
`pytest tests/unit/test_training_validation.py tests/unit/test_training_engine_v5.py tests/unit/test_post_training_and_eval_v5.py tests/unit/test_soren_train_smoke.py -q`

| Point | Result |
|---|---|
| Before | **5 failed, 16 passed, 2 warnings** |
| After | **1 failed, 20 passed** |

Fixed (4):
- `test_training_fails_on_nonfinite_loss_or_gradient[loss]`
- `test_training_fails_on_nonfinite_loss_or_gradient[gradient]`
- `test_scratch_training_rejects_tampered_dataset_tokenizer`
- `test_post_training_and_eval_v5.py::test_multiturn_sft_dpo_orpo_and_promotion_gates`
  (its fixture now produces distinct per-split manifests and safe `.pt` datasets).

Wider unit suite (`pytest tests/unit -q` after): **4 failed, 639 passed, 14 skipped, 1 warning**;
3 of those failures are pre-existing static security source checks unrelated to WP31
(`test_ascend5_security.py::test_studio_does_not_programmatically_authorize_on_load` and
two tests in `test_ascend6_orchestration_security.py`).

## Remaining failure (honest documentation, not fixed here)

`tests/unit/test_training_validation.py::test_warmup_cosine_scheduler_state_restores_on_resume`

1. It asserts `first_state["lr_schedule"] == "warmup_cosine"` on a checkpoint produced by
   `train()` from scratch without `architecture_config`. That path uses the historical
   `LambdaLR` + `_cosine_warmup_lambda` schedule (0-indexed warmup), which is now labelled
   `"cosine_warmup_lambda"` so checkpoint metadata is accurate.
2. It asserts the legacy 4-key scheduler dict
   `{"step": 1, "total_steps": 3, "warmup_steps": 1, "base_lr": 0.01}`.
   Current `WarmupCosineScheduler.state_dict()` has 5 keys
   `{max_lr, min_lr, total_steps, warmup_steps, current_step}` and is explicitly relied on by
   `tests/unit/test_training_engine_v5.py` (e.g. `st["scheduler_state_dict"]["total_steps"] = 4`
   on resume) and by the resume assertions in this very same test
   (`scheduler_state_dict["step"]` / `["total_steps"]`). The `LambdaLR` path stores PyTorch's
   native `LambdaLR.state_dict()` (`base_lrs`, `last_epoch`, `_step_count`, `_last_lr`,
   `lr_lambdas`).

Reverting `WarmupCosineScheduler.state_dict()` to the 4-key shape would break
`WarmupCosineScheduler.load_state_dict`, `test_training_engine_v5.py`, and exact resume for
Veyra-005/007 checkpoints. Emitting a synthetic 4-key dict from `LambdaLR` would similarly
break `LambdaLR.load_state_dict` on resume. This is a stale-test vs current-scheduler
format conflict requiring an owner decision: either update this test's expectations to the
current checkpoint schema, or introduce a dedicated versioned scheduler-state adapter with
explicit migration tests. No safety check or scheduler math was weakened to paper over it.
