# Soren Qwen compatibility (WP35)

**Date:** 2026-12-24

## What the CI no-download suite proves

`ml/foundation/qwen_compat.py` + `tests/unit/test_soren_qwen_compat.py` verify, for an
already-downloaded local snapshot and without any network access:

- the pinned 40-hex commit revision format;
- the **exact** file list and SHA-256 manifest (missing/extra/tampered files fail);
- safetensors-only weights (pickle weights refused regardless of hashes);
- tokenizer presence, a non-empty chat template, and special-token fields;
- a recorded human license-review reference;
- a memory preflight against available RAM (unknown RAM is noted, never silently passed);
- deterministic smoke prompts with a conservative context bound;
- per-response provenance: source model id, pinned revision and artifact hashes on
  every teacher response.

The fixture snapshot is synthetic (tiny tensors + JSON metadata). This proves the
*checks*, not the real Qwen weights.

## What still requires the opt-in pinned remote job

- Downloading or loading any real Qwen weights.
- The human license/rights review recorded in `ml/foundation/teacher_catalog.py`
  (all entries remain unverified until a person signs off).
- GPU execution of teacher generation and any distillation training run.

## Identity rule

Qwen remains an independently identifiable third-party teacher/specialist. Its outputs
are training data with teacher provenance; its weights are never relabelled as native
Soren and never blended into a Soren checkpoint. `trust_remote_code=False` stays the
loader default.
