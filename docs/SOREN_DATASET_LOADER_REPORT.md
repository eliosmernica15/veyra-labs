# WP27 - dataset loader report

**Date:** 2026-12-24
**Branch:** `feature/soren-wp27-dataset-loader`

## Cause

`ml/training/train_loop.py::_read_dataset` and `ml/instruction_tuning/instruction_train_loop.py::_load_dataset`
opened dataset files with `pickle.load`. Dataset files written by `torch.save` (the repo's current
dataset format) carry a persistent-id stream, which plain `pickle.load` cannot read
(`_pickle.UnpicklingError: A load persistent id instruction was encountered`).

## Fix

- Both loaders now use the shared safe loader in `ml/data/serialization.py`
  (`torch.load(..., weights_only=True)` under an allow-list of inert globals: `Path`, `PosixPath`,
  `WindowsPath`, `torch.device`). Legacy `pickle.dump` datasets are refused by default; trusted ones
  are converted explicitly with `scripts/convert_legacy_dataset.py --trust-legacy-pickle`.
- `tests/unit/test_soren_train_smoke.py` was updated to write its fixture dataset with `torch.save`
  (`.pt`) instead of `pickle.dump` (`.pkl`) - the security policy rejects legacy pickles by design.

## Results (local, pinned venv, Windows)

| Suite | Before (branch HEAD) | After |
|---|---|---|
| `test_training_validation.py` | 6 failed | 4 failed |
| `test_cloud_readiness.py::test_checkpoint_resume_on_cpu` | 1 failed | passed |
| `test_stage_b_c_data.py` (2 tests) | 1 failed | passed |
| `test_soren_train_smoke.py` | 4 passed | 4 passed |

## Remaining 4 failures in `test_training_validation.py` (stale expectations, not fixed here)

| Test | Current behaviour | Old test expects |
|---|---|---|
| `test_warmup_cosine_scheduler_state_restores_on_resume` | checkpoint has `scheduler_state_dict` from `WarmupCosineScheduler` (`max_lr`, `min_lr`, `total_steps`, `warmup_steps`, `current_step`) and no `lr_schedule` key | `lr_schedule == "warmup_cosine"` and a 4-key scheduler dict |
| `test_training_fails_on_nonfinite_loss_or_gradient[loss]` | aborts with `RuntimeError("Training aborted due to non-finite loss ...")` | `FloatingPointError("Nonfinite training loss ...")` |
| `test_training_fails_on_nonfinite_loss_or_gradient[gradient]` | same RuntimeError path | `FloatingPointError` |
| `test_scratch_training_rejects_tampered_dataset_tokenizer` | `ValueError("Training dataset tokenizer hash does not match the tokenizer file")` - the check DOES fire | message `"tokenizer fingerprint does not match"` |

The behaviours themselves exist (non-finite abort works, tampered tokenizer is rejected, scheduler state is restored); only the
historical checkpoint-key/exception/message names differ. Changing production names to satisfy them would break the newer
`test_training_engine_v5.py` scheduler contract. Recommended follow-up: either update the old test names (owner decision)
or add compatibility keys (`lr_schedule`) in future checkpoint metadata.
