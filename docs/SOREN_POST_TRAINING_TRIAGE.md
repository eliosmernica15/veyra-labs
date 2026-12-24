# WP29 - post-training / DPO compatibility triage

**Date:** 2026-12-24
**Branch:** `feature/soren-wp29-dpo-compat`

## Fixed

- `ml/training/dpo.py`: `dpo_loss` is now a thin public adapter that accepts the historical
  6-positional-argument form (`pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta`) **and** the current
  model-based form, forwarding both into the single shared `_dpo_loss_from_logprobs` implementation so
  the DPO math exists in one place only.
- `ml/training/checkpoint.py`: `load_checkpoint` now dispatches by detected architecture
  (`veyra-v2`, `veyra-007/008`, `veyra-005/006`, legacy) and forwards checkpoint directories /
  `.safetensors` to `ml.models.loader.load_any_checkpoint`; tied weights are re-tied after loading.
- `ml/evaluation/evaluate.py`: `architecture` label handles configs without `.architecture`.

## Results (local, pinned venv, Windows)

`tests/unit/test_ascend5_model_v2.py tests/unit/test_post_training_and_eval_v5.py tests/unit/test_soren_post_training.py`
- Before: 2 failed, 30 passed
- After: **31 passed**, 1 failed

## Remaining failure

`test_post_training_and_eval_v5.py::test_multiturn_sft_dpo_orpo_and_promotion_gates`
fails inside `ModelBenchmarkHarness.compare_models` with
`ValueError: Evaluation dataset uses the same manifest as training data`.
The benchmark harness's anti-contamination guard fires because the test fixture's
`held_out_data_path` (`entry.test_path`) carries the same `manifest_sha256` value the training
checkpoint recorded for its training split. The guard itself is a real safety feature and was NOT
weakened. The fixture (a single test) needs distinct manifests for train and test splits.
