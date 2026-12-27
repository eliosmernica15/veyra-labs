# Soren teacher-generated SFT data (WP52)

**Date:** 2026-12-27
**Scope:** Teacher-generated supervised fine-tuning (SFT) demonstrations for the
native Soren student, generated on a bounded free CPU runner and stored as a
provenance-carrying dataset.
**Implementation:** `scripts/gen_teacher_sft.py`,
workflow: `.github/workflows/gen-teacher-sft.yml`,
tests: `tests/unit/test_soren_teacher_sft_gen.py`.
Reused pipeline: `ml/foundation/teacher_distillation.py` (prompt pool,
deterministic filters, generation records, dataset manifest) and
`ml/foundation/teacher_catalog.py` (pinned teacher catalog).
Related: `docs/soren/SOREN_DISTILLATION.md`, `docs/soren/SOREN_DATA.md`.

## Independence statement (read first)

The design is owner-approved and deliberately narrow:

- A pinned Qwen3 teacher may be used **during training-data generation only**.
- The final Soren student is **native and independent**: its checkpoints come
  from Soren's own training (`ml/post_training/sft.py` masks prompts and
  supervises assistant turns only). At inference there is **no teacher
  weights file, no teacher API call and no remote specialist** — the teacher
  is absent. `ml/serving/remote_specialist.py` plays no part in this pipeline.
- Teacher outputs are **training data with provenance**, never proof that
  Soren inherited a teacher's capability, and no teacher score may ever be
  reported as a Soren score.

## Why a separate script instead of `run_soren_distillation.py`?

`scripts/run_soren_distillation.py` (WP14) gates generation behind
`require_approved_teacher()`: pinned revision **and** `license_verified=True`
**and** an approved rights review. Every shipped catalog entry is still
`license_verified=False` with rights review `pending`, so that gate refuses
every teacher by design.

WP52 does **not** weaken that gate or edit the catalog. Instead,
`scripts/gen_teacher_sft.py` adds a per-run, human-confirmed override:

- the teacher must be a catalog entry with a **pinned 40-hex revision**;
- its `hardware_class` must be CPU-feasible (`Qwen/Qwen3-0.6B` or
  `Qwen/Qwen3-1.7B`). `Qwen/Qwen3-4B-Instruct-2507` (~8 GB BF16, catalogued
  `single-gpu`) is refused for this bounded CPU job;
- the operator must pass `--i-confirm-review <REF>` on every run. The run is
  refused before any download or generation without it, and the reference is
  recorded verbatim in **every** generation record and in the manifest
  license matrix, so the run can be withdrawn if the review does not hold;
- running with a reference **does not change the catalog**:
  `license_verified` stays `False` until a human records a review in
  `teacher_catalog.py`. Pinning a revision grants no rights; the reference is
  evidence that a human looked, not a machine-granted license.

## License and provenance rules

1. **Catalog pin only.** `--teacher` must match a `TEACHER_CATALOG` entry and
   generation always uses the pinned revision. Arbitrary model ids, `main`
   revisions and local paths are refused.
2. **Review reference required.** `--i-confirm-review <REF>` is mandatory for
   dry runs and execution alike, and is stored as `license_review_ref` in
   every record (validated by `validate_generation_record`, which requires
   teacher id + revision, prompt SHA-256, output SHA-256, `created_utc`,
   `license_review_ref` and a `filter_decision`).
3. **Weights never enter this repository.** Downloads go to the Hugging Face
   cache (`HF_HOME`, which the workflow points at `${{ runner.temp }}`),
   never the checkout. The workflow additionally fails the job if any
   `*.safetensors` file appears in the workspace before upload.
4. **No remote code.** The snapshot is downloaded first
   (`snapshot_download(..., local_files_only=False)` at the pinned revision),
   then loaded from the local snapshot only, with
   `trust_remote_code=False`, `local_files_only=True`, safetensors weights and
   `torch_dtype=float32` on CPU.
5. **Deterministic filters, recorded decisions.** Kept/rejected decisions come
   from `DeterministicFilter` (empty, too short, corrupted, refusal-like,
   repetitive, duplicate/near-duplicate) plus this script's echo check
   (output that merely repeats the prompt). Rejected records keep their
   reasons and hashes but never persist the output text. Filtering is not
   correctness verification (see "Honest expectations").
6. **Manifest first-class.** `write_distillation_artifacts` writes
   `demonstrations.jsonl` (kept prompt/output pairs), `generation_records.jsonl`
   (all records), `dataset_manifest.json` (`soren.dataset_manifest.v1` with the
   teacher provenance hashed into its license matrix) and
   `distillation_summary.json`. The `--output` path is the demonstrations
   JSONL; the other artifacts are written alongside it.

## Prompts

The built-in seed pool contains **120 original prompts written for this
pipeline** (24 each: greeting, general, math, code, summary; no benchmark or
test copies), declared as CC0-1.0 repo-authored text from
`repo:scripts/gen_teacher_sft.py#seed-prompts-v1`. `--num-prompts` selects a
domain-balanced subset round-robin (deterministic; at most the pool size, hard
cap 1000). An optional `--prompts-file` JSONL adds operator prompts (a bare
string or `{"prompt": ..., "domain": ...}` per line); extra prompts keep their
own source provenance, and sealed/test-split prompts in the file are refused
by `build_prompt_pool` exactly like built-in ones.

## Workflow

`.github/workflows/gen-teacher-sft.yml` is **manual dispatch only**
(`workflow_dispatch`): inputs `teacher` (choice of the two CPU-feasible
Qwen3 entries, default 0.6B), `num_prompts` (default 60), `max_new_tokens`
(default 256, script cap 512), `confirm_ref` and `dry_run`. The job is
bounded (`timeout-minutes: 330`, greedy decoding, CPU `float32`).

- `dry_run: true` runs the script without `--execute`: it validates the
  teacher pin, review reference and prompt pool, prints the plan, and
  generates/uploads nothing.
- A real run installs CPU-only `torch` + `transformers`, generates, and
  uploads `demonstrations.jsonl`, `generation_records.jsonl`,
  `dataset_manifest.json` and `distillation_summary.json` with
  `secrets.HF_TOKEN` to **`eliosmernica15/soren-datasets`** under
  `sft/<teacher>/<run-id>/`. The token is read from the secret/environment
  only — never from dispatch inputs, argv, logs or records — and the upload
  step refuses to run without it.

Size honesty: at `float32` the 0.6B teacher is ~2.4 GB of weights and the 1.7B
~6.8 GB, and CPU generation is slow. Start with the 0.6B teacher and small
batches (tens, then low hundreds of prompts); a 330-minute runner budget is a
ceiling, not a promise that any particular batch size fits.

## Union with GSM8K train (separate source)

This script's output is one source among others. The eventual SFT assembly
may union these teacher demonstrations with the **GSM8K train split only**
(`openai/gsm8k`, catalogued in `ml/data/corpus_sources.py` as MIT-claimed at
pinned revision `740312add88f781978c0658806c59bc2815b9866`). Rules for that
union, which happens outside this script:

- GSM8K stays a **separate source** with its own URI, license and manifest
  entry; teacher records never absorb GSM8K provenance and vice versa.
- Only the `train` split may be trained on. The GSM8K `test` split remains
  held-out evaluation material (per `SOREN_DATA.md`); training on test would
  contaminate that evaluation and is out of scope here.
- Teacher-side math seed prompts are original arithmetic word problems, not
  GSM8K copies, and teacher answers are unverified (below) — verified-answer
  math supervision comes from GSM8K train's own answers, not from the teacher.

## Honest capability expectations

- A 0.6B/1.7B CPU teacher produces noisy, sometimes wrong or shallow answers.
  The deterministic filters remove empty/echo/repetitive/refusal-like output;
  they do **not** check factual or arithmetic correctness. Treat every kept
  demonstration as unvetted draft text.
- Hundreds of demonstrations can teach format, tone and stopping behaviour to
  the native student; they cannot impart broad capability. Expect a weak
  student by construction, and evaluate it independently on the sealed Soren
  suite — never with teacher scores.
- Nothing here merges teacher weights into Soren, distils logits, or claims
  capability transfer. The only transfer channel is this text dataset plus
  ordinary SFT on Soren's own architecture.

## Local usage

```bash
# Dry run (default): validate pin + review ref + pool, print plan, write nothing
python scripts/gen_teacher_sft.py \
    --teacher Qwen/Qwen3-0.6B \
    --i-confirm-review <your-recorded-review-ref> \
    --num-prompts 20 \
    --output runs/teacher-sft/demonstrations.jsonl

# Execute: download the pinned snapshot to the HF cache, generate on CPU
python scripts/gen_teacher_sft.py ... --execute
```

Tests (`tests/unit/test_soren_teacher_sft_gen.py`) cover the seed pool,
review-reference refusal, record schema, filter decisions, dry-run behaviour
and source scans using mock generators only — no downloads, no real teacher
generation. Real generation is reserved for the manually dispatched workflow.
