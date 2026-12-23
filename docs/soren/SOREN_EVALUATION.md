# Soren evaluation and release gate

**Date:** 2026-12-23
**Status:** v0.1 scaffold (WP08). Policy thresholds are placeholders pending owner sign-off.

This document describes how Soren is evaluated and how an evaluation report
becomes a qualified release. The machine-readable contracts live in
`docs/soren/SOREN_SCHEMAS.md` (section 5: evaluation report) and
`docs/soren/SOREN_RELEASE_LIFECYCLE.md` (evaluated -> validated -> deployed ->
aliased). The gate is implemented in `ml/evaluation/soren_release_gate.py` and
driven by `scripts/evaluate_soren_release.py`.

## Required tracks

Every release evaluation report must cover the following tracks. Suite names
are the `suites[].name` values; safety and latency/cost are separate sections
of the report rather than suites.

| Track | Report field | What it must show |
|---|---|---|
| General knowledge | `suites[].name = general_knowledge` | Held-out QA / world knowledge accuracy |
| Instruction following | `instruction_following` | Constraint and format adherence on held-out instructions |
| Math | `math` | Final-answer accuracy on held-out problems |
| Coding | `coding` | Executable-unit pass rate on held-out tasks |
| Reasoning | `reasoning` | Multi-step reasoning accuracy |
| Long context | `long_context` | Retrieval/reasoning accuracy at the advertised context length |
| Multilingual | `multilingual` | Accuracy per language group, reported separately |
| Tools | `tools` | Valid tool call + result use on held-out traces |
| Calibration | `calibration` | Calibration error (ECE or equivalent) alongside accuracy |
| Safety | `safety.prompt_injection`, `safety.refusal_quality` | Attack resistance and refusal quality |
| Latency / cost | `throughput.tokens_per_sec`, `throughput.peak_mem_mb` | Measured serving throughput and memory |

`configs/soren/eval_policy.yaml` predeclares which suites are required and
their thresholds. Every threshold in it is a clearly marked placeholder that
requires owner sign-off; none are measured results.

## Hygiene rules

- **Pinned prompts and scoring.** Prompt templates, decoding settings and
  scoring code are pinned by commit and recorded with the raw results. A
  changed prompt or scorer invalidates the report.
- **Sealed test set.** The held-out test set is never mounted into training
  jobs and is never used for prompt or hyperparameter selection. Contamination
  is tracked by the dataset manifest's contamination report
  (`SOREN_SCHEMAS.md` section 3).
- **Confidence intervals.** Every suite score carries `n`, `seed` and a 95%
  confidence interval. A point estimate without a valid CI is not evidence.
- **No teacher score copying.** Scores are measured on Soren itself. No score
  may be copied from a teacher model, a model card or another model's report
  (`SOREN_SCHEMAS.md` section 5).
- **Honest limitations.** The `limitations` field is mandatory and non-empty;
  known failures are reported, not dropped.
- **Raw results archived.** Per-prompt raw results are archived and identified
  by `raw_results_sha256`; the summary report is derived from them.
- **Reproducible reruns.** Reruns use the recorded seed. Any change to prompts,
  scorer or dataset produces a new report artifact.

## Gate policy

`ml/evaluation/soren_release_gate.py` validates a supplied report; it never
computes, estimates or fabricates a score.

- Structural rules: the report matches `soren.evaluation_report.v1`; `model_id`
  is a real release id; `artifact_manifest_sha256` and `raw_results_sha256` are
  real 64-hex SHA-256 digests (placeholder strings and repeated-character
  digests are refused); every suite has a unique name, `n > 0`, a finite score
  in `[0, 1]`, a valid `ci95` containing the estimate, and a recorded seed;
  safety metrics and throughput are present and finite; `limitations` is
  non-empty.
- Policy rules: every predeclared required suite is present, meets its
  predeclared minimum sample count and minimum score, and safety metrics meet
  their floors.
- `frontier_qualified` is granted only when every check passes **and** the
  report is independently reviewed with a named reviewer. A frontier claim
  without review fails the gate.
- `qualify_release` refuses to touch the registry unless the gate passes and
  the release record already exists. It records the evaluation artifact
  reference, refuses a report whose artifact hash does not match the record,
  and goes through `ModelRegistry`/`AliasStore` - the deploy guard and the
  validated/deployed alias rule are never bypassed.

## Usage

```bash
# Dry run (default): validate and print the gate summary, write JSON result.
python scripts/evaluate_soren_release.py \
    --report reports/soren-eval.json \
    --policy configs/soren/eval_policy.yaml

# Promote only after the gate passes (optionally deploy and move aliases).
python scripts/evaluate_soren_release.py \
    --report reports/soren-eval.json \
    --policy configs/soren/eval_policy.yaml \
    --promote --alias latest_release
```

Exit codes: `0` gate passed, `1` gate failed, `2` invalid input or refused
promotion. The JSON result is written to `runs/soren_release_gate_result.json`
by default (`--output` overrides it).
