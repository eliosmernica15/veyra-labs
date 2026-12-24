# Soren-125M candidate model card

**Status:** candidate card, 2026-12-23. This is **not** a release artifact. No
Soren checkpoint has been trained or published, so this card describes the
verified architecture and the honest state of the project - it contains no
benchmark metrics and no capability claims.

## Model details

| Field | Value |
|---|---|
| Release ID | `soren-125m-v0.1` (candidate; not published) |
| Display name | Soren |
| Family / origin | `soren` / `native_veyra` |
| Architecture | `veyra-007` (`Veyra007ForCausalLM`) |
| Parameters (total) | **124,278,528** - verified: `param_estimate()` equals the instantiated model's `num_parameters()` |
| Parameters (active per token) | 121,917,696 |
| Context length | 2,048 tokens |
| Vocabulary size (config) | 32,768 |
| Weight format | safetensors (inherits the Veyra-007 checkpoint format and loader) |
| Training run | none |
| Evaluation report | none |
| License | **TBD by the owner** |

## Lineage and provenance

- Soren is a first-party Veyra Labs family derived from the native Veyra-007
  decoder. It is not a third-party model, wrapper, or a renamed checkpoint.
- `ml/models/soren.py` builds the configuration from `Veyra007Config` and the
  model from `Veyra007ForCausalLM` (`ml/models/veyra007_008.py`); no architecture
  code is forked or copied.
- No third-party weights are used. Teacher provenance is empty: no teacher has
  been approved and no distillation run has happened. A Qwen (or other)
  checkpoint is never labelled Soren.
- The Soren-3B specification (`3,003,336,704` parameters, `2,986,555,392`
  active per token) is an **analytical estimate only**. No 3B weights were
  allocated; `ml/models/soren_scale.py` and its tests enforce that a 3B model is
  never instantiated.

## Architecture summary

- Decoder-only dense transformer: 12 layers, width 768, 12 query heads and 4 KV
  heads (grouped-query attention), head dimension 64, SwiGLU feed-forward with
  intermediate width 2,816.
- Pre-RMSNorm blocks, QK-RMSNorm on attention, NTK-aware rotary position
  embeddings (RoPE), and tied input/output embeddings.
- Two Multi-Token Prediction (MTP) lookahead heads with loss weight 0.25; the
  MTP heads are bypassed at standard decode, which is why the active count is
  lower than the total.
- No MoE and no hybrid linear attention in this configuration. MoE and hybrid
  Soren variants are separate specs with their own measured counts and are
  never labelled with the dense model's count.

## Context

Advertised context is **2,048 tokens**. No long-context evaluation exists; any
long-context claim would have to be measured at the advertised length first.

## Tokenizer binding requirement

- One immutable tokenizer per checkpoint. `ml/tokenizer/schema.py` helpers write
  a versioned tokenizer with its `tokenizer_sha256`, vocabulary size and special
  token map, and `verify_tokenizer_checkpoint_binding()` / the checkpoint
  loader reject a mismatched digest or vocabulary before training resume or
  inference.
- The SFT path requires the tokenizer to define `</s>`, `<|eot|>` and `<pad>`.
- Dataset artifacts record the tokenizer path, its SHA-256 and the tokenizer
  manifest SHA-256, so data cannot be silently re-tokenized.
- **No Soren tokenizer has been selected or published yet.** The configured
  vocabulary size of 32,768 is an embedding-size setting, not evidence that a
  tokenizer of that size was trained.

## Training data

**None yet.** No Soren pretraining run has happened, so no data has trained this
model. Corpus ingestion is pending the dataset rights/license review, and no
teacher is approved.

The pipeline that will govern data is in place: `ml/data/soren_dataset_manifest.py`
builds the `soren.dataset_manifest.v1` manifest with per-source provenance
(URI, verified license, SHA-256), document-level split isolation, deduplication,
13-gram benchmark-contamination checks and PII redaction. The policy is in
`docs/soren/SOREN_DATA.md`. A manifest is not a claim that data was approved or
used.

## Evaluation

**None yet.** No benchmark scores exist for Soren, and none may be quoted.

The evaluation harness and release gate exist (`ml/evaluation/soren_release_gate.py`,
policy in `docs/soren/SOREN_EVALUATION.md`), but the policy thresholds are
placeholders pending owner sign-off. Required tracks include general knowledge,
instruction following, math, coding, reasoning, long context, multilingual,
tools, calibration, safety and throughput. Any future report must carry `n`,
seed and a 95% confidence interval per suite plus a raw-results SHA-256. No
score may be copied from a teacher model or model card.

## Intended use

**Research only.** Intended for internal Veyra Labs research on architecture,
training pipelines and serving. It is not an assistant, not a product, and not
suitable for production, decision-making, or safety-critical use. No
instruction-following or language-generation capability is claimed.

## Limitations

- No trained weights exist. The parameter count is verified; capability is not.
- Context is limited to 2,048 tokens.
- An untrained configuration cannot answer questions or follow instructions.
- The tokenizer is not yet chosen or published.
- The 3B specification is an estimate; nothing above 125M has been instantiated.
- The local control machine is CPU-only; real training requires remote GPU
  hardware and an owner-approved budget (currently 0 USD).

## Safety notes

- Not deployed. No safety alignment and no safety evaluation has been run;
  prompt-injection and refusal-quality tracks are planned but have no results.
- The serving runtime refuses registry records that are not validated/deployed
  or that have no license (`ml/serving/soren_runtime.py`).
- The admin API requires authentication, and autonomous agent execution stays
  disabled.
- Do not present this candidate as safe or aligned; it has not been assessed.

## License

**TBD by the owner.** No license is granted by this card and nothing may be
distributed until the owner records one. Third-party components keep their own
licenses.

## Claims policy

- Only measured, artifact-backed values may appear in a Soren card. This
  candidate card has no benchmark metrics because none exist.
- Parameter counts are exact only when `param_estimate()` is verified against an
  instantiated model (Soren-125M). Every other size is explicitly labelled an
  estimate.
- No "frontier", "best", "state of the art" or parity claim may be made without
  release qualification: a passing release gate on hidden held-out data against
  predeclared thresholds, with independent review. Frontier status lives on the
  registry release record, never in a card alone
  (`docs/soren/SOREN_RELEASE_LIFECYCLE.md`).
- Teacher scores, model-card numbers and LLM-judge opinions are never reported
  as Soren scores.
