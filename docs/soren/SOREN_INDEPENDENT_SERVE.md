# Soren independent evaluation and offline serving (WP53)

**Date:** 2026-12-27
**Status:** implemented for the native backend; GGUF export is a documented
stub (see [GGUF export status](#gguf-export-status)).

This document describes how a Soren checkpoint is evaluated independently of
any teacher or third-party model, and how final inference stays fully offline.
It complements `docs/soren/SOREN_EVALUATION.md` (gate/policy rules) and
`docs/soren/SOREN_DEPLOYMENT.md` (deployment tiers); where they disagree on
mechanics, the code named below wins.

## Final inference is fully offline

The supported serving path is the native backend:

- `ml/serving/native_veyra.py` (`NativeVeyraBackend`) loads an exact local
  checkpoint directory through `ml/models/loader.py` (`load_any_checkpoint`). There
  is no random-weight fallback and no download: weights and tokenizer are read
  from the local checkpoint directory, and the loader/backend verify the
  weights SHA-256 recorded in `metadata.json`, the tokenizer file hash, the
  tokenizer vocabulary size against the checkpoint config, and (when a registry
  record is supplied) the record's weight/tokenizer/artifact-manifest hashes.
  A swapped file is refused with `CheckpointMismatchError`, not served.
- `services/api/model_service.py` (`ModelService`) resolves models only through
  the registry: a checkpoint that is not a `validated`/`deployed` record is
  invisible to the catalog and cannot be served, however valid its files are.
  `scripts/serve_soren_demo.py` and `scripts/eval_soren_checkpoint.py` use the
  same pattern: build one scratch-registry `validated` record from hashes
  computed from the actual files, attach `NativeVeyraBackend`, and resolve the
  backend through `ModelService.backend_for(...)`.
- Evaluation adds no network either. `scripts/eval_soren_checkpoint.py` loads
  the checkpoint the same way, runs the JSONL suites with deterministic
  checkers (`ml/evaluation/soren_eval_runner.py`), and executes `python_test`
  checkers only inside the local subprocess sandbox
  (`ml/post_training/grpo.py`, `SubprocessSandbox`) - never unsandboxed in the
  evaluation process. `--list` loads no backend at all.

Nothing in the WP53 evaluation or export paths calls a hosted API, downloads
weights/tokenizers, or consults a teacher model for a score.

## Held-out fixture suites

`tests/fixtures/soren_eval_tasks/` holds hand-written, sealed-style fixture
suites (21 tasks total, all original; well under the 60-task ceiling):

| File | Suite | Tasks | Checkers |
|---|---|---:|---|
| `chat.jsonl` | `chat` | 6 | `exact_match`, `regex` (greeting, capitals, one-sentence explanations) |
| `math.jsonl` | `math` | 9 | `exact_match`, `numeric`, `regex` (arithmetic plus original GSM-style word problems - e.g. notebooks/change, bags of apples; **not** copied GSM8K items) |
| `code.jsonl` | `code` | 4 | `python_test` (executed only in the sandbox) |
| `coding.jsonl` | `coding` | 1 | `python_test` |
| `structured_output.jsonl` | `structured_output` | 1 | `json_schema` |

```bash
python scripts/run_soren_eval.py --tasks-dir tests/fixtures/soren_eval_tasks --list
python scripts/eval_soren_checkpoint.py --list
# -> 5 suite(s), 21 task(s)
```

These fixtures are sealed-style: they are never training data, never used for
prompt or hyperparameter selection, and changing a prompt or checker creates a
new comparison baseline (old reports are not comparable to new ones). They are
deliberately tiny smoke suites for the *pipeline*; they are not a benchmark.

## Running an independent evaluation

```bash
# Report-only (default): schema-valid report, gate checked without thresholds.
python scripts/eval_soren_checkpoint.py \
    --checkpoint /path/to/checkpoint \
    --output reports/soren_checkpoint_eval.json

# Enforce the predeclared policy thresholds (configs/soren/eval_policy.yaml,
# or pass an explicit policy path after --policy).
python scripts/eval_soren_checkpoint.py \
    --checkpoint /path/to/checkpoint --policy
```

The script prints a per-suite table (`suite`, `n`, `score`, `ci95`, `seed`)
plus measured throughput, writes the report JSON and the raw per-task results
(`<output-stem>.raw.jsonl`, hashed into the report as `raw_results_sha256`),
and exits with the gate result: `0` gate passed, `1` gate failed, `2` invalid
input / refused checkpoint. `--max-new-tokens` is clamped to fit the
checkpoint's context length when that length is known.

Report-only mode still runs the full structural gate (identity, real SHA-256
digests, suite `n`/`score`/`ci95`/`seed`, throughput presence, honest
`limitations`); it does not enforce score/sample thresholds. `--policy` adds
the required-suite and threshold rules from the policy file. Note the policy
in `configs/soren/eval_policy.yaml` is still a placeholder pending owner
sign-off (see `docs/soren/SOREN_EVALUATION.md`), and its required suites are
the release tracks, not these fixture suites - so a policy run over fixture
suites is expected to fail on missing required suites. That failure is the
policy working as declared, not an evaluation error.

## What the numbers mean - and do not mean

- **Measured, per checkpoint, on these fixtures only.** Every score comes from
  one `backend.generate()` call per task scored by the task's declared
  deterministic checker. There is no LLM judge and no copied teacher score.
- **Tiny suites, wide intervals.** With 1-9 tasks per suite, the 95% Wilson
  intervals are wide (a 1/1 suite still reports roughly `[0.21, 1.0]`). Treat
  scores as pipeline smoke signals, never as capability estimates, and never
  compare them to public benchmark numbers (GSM8K, HumanEval, ...) - the math
  items are original word problems in that style, not items from those sets.
- **Tiny checkpoints score near zero, honestly.** An untrained or briefly
  trained checkpoint is expected to score at or near zero on most suites. The
  report's `limitations` say so explicitly; a near-zero result measures that
  checkpoint on these fixtures. It is neither a pipeline failure nor evidence
  about any other checkpoint.
- **Scripted-backend numbers are not model scores.** Unit tests drive the
  suites with a scripted backend returning canned answers. Those runs verify
  the checkers deterministically and are labelled scripted in the test report;
  they must never be reported as a model's results.
- **Safety is omitted, not inferred.** No fixture suite measures
  `prompt_injection` or `refusal_quality`, so both are absent from the report
  and called out in `limitations`. Capability scores are never reused as
  safety evidence.
- **Throughput is this process on this hardware.** `tokens_per_sec` is
  measured from the run's own completion tokens and elapsed time;
  `peak_mem_mb` is recorded only where the platform reports it and is
  otherwise omitted with a limitation note. Neither transfers to other
  hardware or load.

## GGUF export status

`scripts/export_gguf.py` is an honest stub. Real GGUF conversion requires
llama.cpp tooling (`convert_hf_to_gguf.py`, `llama-quantize`) plus a verified
tensor-name/metadata mapping for the veyra architectures; that tooling is not
vendored here and a valid conversion cannot be produced without it. The stub
therefore refuses to fake a `.gguf` binary (a `.gguf` `--output` path exits `2`
and creates nothing) and instead:

1. validates the checkpoint binding - `weights_sha256`/`tokenizer_sha256` in
   `metadata.json` (and a demo-style `manifest.json` when present) must match
   the actual files, and the tokenizer vocabulary must match the config;
2. reads the tensor inventory (name/shape/dtype) from the safetensors header
   via `safetensors.safe_open`, without converting tensor data;
3. writes an export-manifest JSON (`soren.gguf_export_manifest.v1`) with those
   tensors, the artifact hashes/digest, `gguf_produced: false`, and the
   quantization plan (requested, **not applied**).

```bash
python scripts/export_gguf.py \
    --checkpoint /path/to/checkpoint \
    --output reports/soren_gguf_export_manifest.json
# STUB: no .gguf binary was produced; ...
```

A real GGUF path requires, in order: llama.cpp tooling present and pinned; a
veyra architecture adapter (tensor naming, KV/metadata fields, tokenizer
mapping); conversion; quantization with `llama-quantize`; and a load-parity
check showing llama.cpp serving outputs matching the native backend within
quantization tolerance. Until all of that exists and is tested, the native
backend above is the supported offline path and no `.gguf` artifact should be
claimed or shipped.

## Promotion rules

An evaluation report alone promotes nothing. Promotion follows
`docs/soren/SOREN_EVALUATION.md` and `ml/evaluation/soren_release_gate.py`:

1. Build the report with pinned prompts/checkers/decoding and the recorded
   seed; archive the raw results (their SHA-256 is in the report). Any change
   to tasks, checkers, or seed produces a new report.
2. Run the gate: structural rules always; policy thresholds only via
   `--policy`, and only once the owner has signed off real thresholds in
   `configs/soren/eval_policy.yaml` (current values are placeholders).
3. `qualify_release` records the evaluation only if the gate passes, the
   release record already exists, and the report's artifact-manifest hash
   matches the record. Aliases move only for `validated`/`deployed` records,
   through the registry's own guards - the deploy guard is never bypassed.
4. `frontier_qualified` additionally requires an independent review with a
   named reviewer and predeclared thresholds. A WP53 fixture run can never
   satisfy this by itself.
5. Never copy a teacher/public score into a Soren report, never train or tune
   on the held-out fixtures, and never drop a failing suite: known failures
   belong in `limitations`.

## Files

| Path | Role |
|---|---|
| `tests/fixtures/soren_eval_tasks/*.jsonl` | Held-out fixture suites (chat/math/code/coding/structured_output). |
| `scripts/eval_soren_checkpoint.py` | Offline checkpoint evaluation -> gate-schema report. |
| `scripts/run_soren_eval.py` | Registry-release evaluation (existing WP23 runner). |
| `scripts/export_gguf.py` | GGUF export stub: validated manifest, no fake binary. |
| `ml/evaluation/soren_eval_runner.py` | Deterministic checkers, suite runner, report builder. |
| `ml/evaluation/soren_release_gate.py` | Report schema, policy loading, gate, promotion. |
| `tests/unit/test_soren_eval_serve.py` | WP53 tests (offline; scripted backend labelled). |
