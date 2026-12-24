# Soren teacher distillation

**Date:** 2026-12-23
**Scope:** Phase 10 (WP14) - prompt pool, teacher adapters, provenance records,
deterministic filtering and the distillation dataset manifest.

Implementation: `ml/foundation/teacher_distillation.py`,
CLI: `scripts/run_soren_distillation.py`,
tests: `tests/unit/test_soren_distillation.py`.
Related: `docs/soren/ADR-0003-teacher-strategy.md`,
`docs/soren/SOREN_DATA.md`, `docs/soren/SOREN_SCHEMAS.md` (section 3).

Teacher outputs are **training data with provenance**, never proof that Soren
inherited a teacher's capabilities.

## Teacher selection

- A teacher must be in the pinned catalog (`ml/foundation/teacher_catalog.py`)
  with a full 40-character commit revision, a human-verified license and an
  approved rights review with a non-empty review reference.
- `require_approved_teacher(model_id)` is the only gate. It runs before any
  model, tokenizer, file or network code is touched; the shipped catalog has
  no approved entries, so nothing can load by default.
- `HuggingFaceTeacher` is local-only: it wraps `ml.foundation.hf_loader` with
  `trust_remote_code=False` and never downloads. Qwen models stay
  independently identifiable third-party foundations; their weights are never
  blended into a Soren checkpoint.

## Prompt pool

`build_prompt_pool(tasks)` accepts only approved, non-test training tasks
(`split="train"`, `rights_status="approved"`). It refuses, with
`SealedPromptRefused`, any prompt whose task is marked `sealed`, whose split is
`test`, `challenge`, `benchmark` or `eval` (validation is refused too), or whose
source URI/split is listed in `sealed_sources`. The sealed test set is never
mounted into distillation.

Prompt identity is deterministic: identical prompt text is folded into one
entry with `prompt_id = "p-" + sha256(text)[:16]`, its full SHA-256, sorted
domain tags and sorted source provenance (`uri`, verified `license`). The pool
payload hashes to `prompt_pool_sha256`, independent of input order. Prompt
files are untrusted input and are re-validated on every load.

## Scoring with deterministic tools

No model judges another model's output in this pipeline. Acceptance is based
on deterministic checks only:

- the exact/near duplicate checks below;
- n-gram contamination against held-out benchmark text;
- text heuristics (empty, too short, corrupted, refusal, repetition);
- where a task has a verifiable answer, the repository's deterministic
  verifiers (`ml.distillation.distillation.verify_math_answer`,
  `verify_code_solution`) are the only acceptable scorers.

Teacher self-reports, model-card scores and LLM-judge scores are never used as
evidence.

## Filtering

`DeterministicFilter` runs in a fixed order and records every reason:
`empty_output`, `too_short`, `corrupted_output`, `refusal_detected`,
`repetitive_output`, `exact_duplicate` (normalized text hash),
`near_duplicate` (Jaccard over normalized word n-grams, default n=5,
threshold 0.8) and `benchmark_contamination` (13-gram overlap with held-out
benchmark text). Only kept outputs enter the duplicate state, so a rejected
output never blocks a later clean one. Rejections keep their SHA-256 and
reasons but the teacher output text is not persisted.

## Provenance records

Every generation becomes a record validated by
`validate_teacher_generation_record` (and the stricter
`validate_generation_record`): teacher model id and 40-hex revision, prompt id
and SHA-256, generation parameters, `created_utc`, output SHA-256,
`license_review_ref` and `filter_decision` (`kept`/`rejected`) with reasons.
Kept records also carry the prompt and output text; their hashes are
re-verified on read. Records are written as canonical JSONL.

## Dataset manifest

`write_distillation_artifacts(output_dir, ...)` writes:

- `generation_records.jsonl` - every record, kept and rejected;
- `demonstrations.jsonl` - kept demonstrations only;
- `dataset_manifest.json` - a `soren.dataset_manifest.v1` built by
  `ml/data/soren_dataset_manifest.py`;
- `distillation_summary.json` - teacher provenance and all artifact digests.

Manifest sources are the prompt sources, each with its verified license and a
content digest over the prompts drawn from it. Splits are `train = kept` and
zero for `validation`/`test`/`challenge`. The dedup report pins the prompt pool
and both JSONL digests plus rejection counts; the contamination report records
the n-gram size and contaminated output count; the license matrix hashes the
teacher provenance (model id, revision, license review reference) and source
licenses. `revision` defaults to the demonstrations SHA-256, an immutable
content identity. The manifest is written canonically and
`dataset_manifest_sha256` is returned; `verify_manifest()` re-hashes it.

## CLI

```bash
# dry run (default): validate teacher, prompts and settings; write nothing
python scripts/run_soren_distillation.py \
    --teacher Qwen/Qwen3-0.6B \
    --prompts prompts.json \
    --output-dir runs/soren/distill-qwen3-0.6b

# execute (needs an approved teacher and a local snapshot, or recorded outputs)
python scripts/run_soren_distillation.py ... --execute
python scripts/run_soren_distillation.py ... --execute --recorded-outputs saved.jsonl
```

Optional flags: `--sealed-source` (repeatable), `--benchmark-texts`,
`--max-new-tokens`, `--temperature`, `--seed`, `--created-utc`, `--dataset-id`.
Authentication is never accepted as an argument: no token option exists, and
any runtime credential comes from the environment, never from argv, logs or
records.

## Student evaluation rules

- Teacher outputs are data, not capability proof. A student trained on them is
  evaluated independently with the Soren evaluation suite
  (`docs/soren/SOREN_EVALUATION.md`).
- No teacher score, model-card number or benchmark figure is ever reported as
  a Soren score.
- Held-out `test`/`challenge` data is never used for prompt selection,
  filtering thresholds or hyperparameters.
- A distillation run only produces a dataset manifest; promoting a student
  release still requires the full release gate.
